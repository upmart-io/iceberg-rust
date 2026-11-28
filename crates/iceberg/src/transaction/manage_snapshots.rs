// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;

use crate::spec::{MAIN_BRANCH, SnapshotReference, SnapshotRetention};
use crate::table::Table;
use crate::transaction::action::{ActionCommit, TransactionAction};
use crate::{Error, ErrorKind, Result, TableRequirement, TableUpdate};

enum Change {
    CreateTag { name: String, snapshot_id: i64 },
    ReplaceTag { name: String, snapshot_id: i64 },
    SetMaxRefAgeMs { name: String, max_ref_age_ms: i64 },
    RemoveSnapshots { snapshot_ids: Vec<i64> },
}

/// A transaction action that changes tags and removes snapshots by id, following Java
/// `ManageSnapshots`.
///
/// Changes apply in the order they were added, to the table as the transaction has it at this
/// action, so a tag can name a snapshot an earlier action of the same transaction adds. Each
/// changed ref is asserted at its value in the transaction's base, or absent, as Java's
/// `UpdateRequirements` does for a `set-snapshot-ref`.
///
/// These requirements fence a writer only through
/// [`Transaction::prepare_commit`](crate::transaction::Transaction::prepare_commit).
/// [`Transaction::commit`](crate::transaction::Transaction::commit) reloads the table and
/// re-applies the action on a stale base, as Java's transaction retry does, so a stale writer's
/// change then lands.
pub struct ManageSnapshotsAction {
    changes: Vec<Change>,
}

impl ManageSnapshotsAction {
    pub(crate) fn new() -> Self {
        Self { changes: vec![] }
    }

    /// Create tag `name` at `snapshot_id`; the commit fails if a ref of that name exists, or if
    /// `name` is `main`.
    pub fn create_tag(mut self, name: impl Into<String>, snapshot_id: i64) -> Self {
        self.changes.push(Change::CreateTag {
            name: name.into(),
            snapshot_id,
        });
        self
    }

    /// Move the existing tag `name` to `snapshot_id`, keeping its retention; the commit fails if
    /// `name` is absent or a branch.
    pub fn replace_tag(mut self, name: impl Into<String>, snapshot_id: i64) -> Self {
        self.changes.push(Change::ReplaceTag {
            name: name.into(),
            snapshot_id,
        });
        self
    }

    /// Set how long ref `name` is kept by snapshot expiry once its snapshot is older than
    /// `max_ref_age_ms`, overriding `history.expire.max-ref-age-ms`; the commit fails if `name`
    /// is absent or `max_ref_age_ms` is not positive.
    pub fn set_max_ref_age_ms(mut self, name: impl Into<String>, max_ref_age_ms: i64) -> Self {
        self.changes.push(Change::SetMaxRefAgeMs {
            name: name.into(),
            max_ref_age_ms,
        });
        self
    }

    /// Remove these snapshots from the table metadata, and their statistics.
    ///
    /// Unlike [`ExpireSnapshotsAction`](crate::transaction::ExpireSnapshotsAction), nothing else
    /// is selected or removed and no ref is asserted. Ids the table does not have are ignored, as
    /// in Java. When the commit is prepared, it fails if a ref of the table it is built on still
    /// names one of the snapshots once this action's tag changes are applied. That check is not
    /// sent: if another writer points a ref at one of them before the commit lands, the catalog
    /// removes the snapshot and drops that ref, as Java's and this crate's metadata builders do.
    /// No file is deleted: data, manifest and manifest list files stay in storage.
    pub fn remove_snapshots(mut self, snapshot_ids: impl IntoIterator<Item = i64>) -> Self {
        self.changes.push(Change::RemoveSnapshots {
            snapshot_ids: snapshot_ids.into_iter().collect(),
        });
        self
    }
}

#[async_trait]
impl TransactionAction for ManageSnapshotsAction {
    fn has_fixed_commit_uuid(&self) -> bool {
        false
    }

    fn refuses_rebase(&self) -> bool {
        false
    }

    async fn commit(self: Arc<Self>, table: &Table) -> Result<ActionCommit> {
        let metadata = table.metadata();
        let mut refs: HashMap<&str, SnapshotReference> = metadata
            .refs
            .iter()
            .map(|(name, r)| (name.as_str(), r.clone()))
            .collect();
        let mut changed: Vec<&str> = vec![];
        let mut removed: Vec<i64> = vec![];
        for change in &self.changes {
            let (name, reference) = match change {
                Change::CreateTag { name, .. } if name == MAIN_BRANCH => {
                    return Err(Error::new(
                        ErrorKind::DataInvalid,
                        "Cannot create a tag named main: main is the table's current branch",
                    ));
                }
                Change::CreateTag { name, snapshot_id } => {
                    if refs.contains_key(name.as_str()) {
                        return Err(Error::new(
                            ErrorKind::DataInvalid,
                            format!("Ref {name} already exists"),
                        ));
                    }
                    (
                        name,
                        SnapshotReference::new(*snapshot_id, SnapshotRetention::Tag {
                            max_ref_age_ms: None,
                        }),
                    )
                }
                Change::ReplaceTag { name, snapshot_id } => match refs.get(name.as_str()) {
                    None => {
                        return Err(Error::new(
                            ErrorKind::DataInvalid,
                            format!("Tag does not exist: {name}"),
                        ));
                    }
                    Some(r) if r.is_branch() => {
                        return Err(Error::new(
                            ErrorKind::DataInvalid,
                            format!("Ref {name} is a branch not a tag"),
                        ));
                    }
                    Some(r) => (
                        name,
                        SnapshotReference::new(*snapshot_id, r.retention.clone()),
                    ),
                },
                Change::SetMaxRefAgeMs {
                    name,
                    max_ref_age_ms,
                } => {
                    // The spec requires a positive age, as Java's SnapshotRef.Builder checks.
                    if *max_ref_age_ms <= 0 {
                        return Err(Error::new(
                            ErrorKind::DataInvalid,
                            format!(
                                "Max reference age must be greater than 0, got {max_ref_age_ms}"
                            ),
                        ));
                    }
                    let Some(r) = refs.get(name.as_str()) else {
                        return Err(Error::new(
                            ErrorKind::DataInvalid,
                            format!("Ref does not exist: {name}"),
                        ));
                    };
                    let mut retention = r.retention.clone();
                    match &mut retention {
                        SnapshotRetention::Branch {
                            max_ref_age_ms: m, ..
                        }
                        | SnapshotRetention::Tag { max_ref_age_ms: m } => {
                            *m = Some(*max_ref_age_ms)
                        }
                    }
                    (name, SnapshotReference::new(r.snapshot_id, retention))
                }
                Change::RemoveSnapshots { snapshot_ids } => {
                    removed.extend(
                        snapshot_ids
                            .iter()
                            .filter(|id| metadata.snapshot_by_id(**id).is_some()),
                    );
                    continue;
                }
            };
            if !changed.contains(&name.as_str()) {
                changed.push(name);
            }
            refs.insert(name, reference);
        }
        removed.sort_unstable();
        removed.dedup();
        for id in &removed {
            let mut names: Vec<&str> = refs
                .iter()
                .filter(|(_, r)| r.snapshot_id == *id)
                .map(|(name, _)| *name)
                .collect();
            if !names.is_empty() {
                names.sort_unstable();
                return Err(Error::new(
                    ErrorKind::DataInvalid,
                    format!("Cannot remove snapshot {id}: still referenced by {names:?}"),
                ));
            }
        }

        let mut updates = vec![];
        let mut requirements = vec![];
        for name in changed {
            updates.push(TableUpdate::SetSnapshotRef {
                ref_name: name.to_string(),
                reference: refs[name].clone(),
            });
            requirements.push(TableRequirement::RefSnapshotIdMatch {
                r#ref: name.to_string(),
                snapshot_id: metadata.refs.get(name).map(|r| r.snapshot_id),
            });
        }
        if !removed.is_empty() {
            let stats = removed.iter().flat_map(|&snapshot_id| {
                let file = metadata
                    .statistics_for_snapshot(snapshot_id)
                    .map(|_| TableUpdate::RemoveStatistics { snapshot_id });
                let partition = metadata
                    .partition_statistics_for_snapshot(snapshot_id)
                    .map(|_| TableUpdate::RemovePartitionStatistics { snapshot_id });
                file.into_iter().chain(partition)
            });
            let stats: Vec<TableUpdate> = stats.collect();
            updates.push(TableUpdate::RemoveSnapshots {
                snapshot_ids: removed,
            });
            updates.extend(stats);
        }
        Ok(ActionCommit::new(updates, requirements))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::memory::tests::new_memory_catalog;
    use crate::spec::{
        DataContentType, DataFile, DataFileBuilder, DataFileFormat, FormatVersion, Literal,
        MAIN_BRANCH, NestedField, PrimitiveType, Schema, SnapshotReference, SnapshotRetention,
        StatisticsFile, Struct, Type,
    };
    use crate::table::Table;
    use crate::transaction::tests::make_v3_minimal_table_in_catalog;
    use crate::transaction::{ApplyTransactionAction, Transaction};
    use crate::{
        Catalog, ErrorKind, TableCommit, TableCreation, TableIdent, TableRequirement, TableUpdate,
    };

    const TAG: &str = "authority";

    async fn table_with_one_append(catalog: &impl Catalog) -> Table {
        let table = make_v3_minimal_table_in_catalog(catalog).await;
        let file = DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path("test/base.parquet".to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(1)
            .partition_spec_id(table.metadata().default_partition_spec_id())
            .partition(Struct::from_iter([Some(Literal::long(300))]))
            .build()
            .unwrap();
        let tx = Transaction::new(&table);
        tx.fast_append()
            .add_data_files(vec![file])
            .apply(tx)
            .unwrap()
            .commit(catalog)
            .await
            .unwrap()
    }

    /// A commit that adds snapshot `id` off `main` and points the tag at it.
    async fn rotation(table: &Table, id: i64, removed: &[i64]) -> TableCommit {
        let tx = Transaction::new(table);
        let tx = tx
            .fast_append()
            .stage_only()
            .set_snapshot_id(id)
            .set_snapshot_properties(HashMap::from([("rotation".into(), "true".into())]))
            .apply(tx)
            .unwrap();
        let tags = tx.manage_snapshots();
        let tags = if table.metadata().refs.contains_key(TAG) {
            tags.replace_tag(TAG, id)
        } else {
            tags.create_tag(TAG, id)
        };
        let tx = tags
            .remove_snapshots(removed.iter().copied())
            .apply(tx)
            .unwrap();
        tx.prepare_commit().await.unwrap()
    }

    fn data_file(path: &str) -> DataFile {
        DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path(path.to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(1)
            .partition_spec_id(0)
            .partition(Struct::from_iter([Some(Literal::long(300))]))
            .build()
            .unwrap()
    }

    async fn append(catalog: &impl Catalog, table: &Table, path: &str) -> Table {
        let tx = Transaction::new(table);
        tx.fast_append()
            .add_data_files([data_file(path)])
            .apply(tx)
            .unwrap()
            .commit(catalog)
            .await
            .unwrap()
    }

    fn actions(commit: &TableCommit) -> Vec<String> {
        serde_json::to_value(commit.updates())
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|u| u["action"].as_str().unwrap().to_string())
            .collect()
    }

    #[tokio::test]
    async fn test_rotation_adds_a_tagged_snapshot_and_leaves_main() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let main = base.metadata().current_snapshot_id();

        let commit = rotation(&base, 7, &[]).await;

        assert_eq!(actions(&commit), ["add-snapshot", "set-snapshot-ref"]);
        assert_eq!(commit.requirements(), [
            TableRequirement::UuidMatch {
                uuid: base.metadata().uuid()
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: TAG.to_string(),
                snapshot_id: None
            },
        ]);
        let TableUpdate::SetSnapshotRef {
            ref_name,
            reference,
        } = &commit.updates()[1]
        else {
            panic!("expected set-snapshot-ref");
        };
        assert_eq!(ref_name, TAG);
        assert_eq!(
            reference,
            &SnapshotReference::new(7, SnapshotRetention::Tag {
                max_ref_age_ms: None
            })
        );

        let after = catalog.update_table(commit).await.unwrap();
        assert_eq!(after.metadata().current_snapshot_id(), main);
        let tagged = after.metadata().snapshot_for_ref(TAG).unwrap();
        assert_eq!(tagged.snapshot_id(), 7);
        assert_eq!(tagged.parent_snapshot_id(), main);
        assert_eq!(
            tagged.summary().additional_properties.get("rotation"),
            Some(&"true".to_string())
        );
        let manifests = |table: &Table, id: i64| {
            let table = table.clone();
            async move {
                let snapshot = table.metadata().snapshot_by_id(id).unwrap();
                let list = table.manifest_list_reader(snapshot).load().await.unwrap();
                list.entries()
                    .iter()
                    .map(|m| m.manifest_path.clone())
                    .collect::<Vec<_>>()
            }
        };
        assert_eq!(
            manifests(&after, 7).await,
            manifests(&after, main.unwrap()).await
        );
    }

    #[tokio::test]
    async fn test_rotation_removing_the_old_tag_snapshot_refuses_a_request_held_before_it() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let older = base.metadata().current_snapshot_id().unwrap();
        let base = append(&catalog, &base, "test/second.parquet").await;
        let first = catalog
            .update_table(rotation(&base, 7, &[]).await)
            .await
            .unwrap();
        let held = rotation(&first, 8, &[]).await;

        let commit = rotation(&first, 9, &[7]).await;

        assert_eq!(actions(&commit), [
            "add-snapshot",
            "set-snapshot-ref",
            "remove-snapshots"
        ]);
        assert_eq!(commit.requirements(), [
            TableRequirement::UuidMatch {
                uuid: base.metadata().uuid()
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: TAG.to_string(),
                snapshot_id: Some(7)
            },
        ]);
        // Only a move of main that adds no snapshot, such as this rollback, leaves the rotation
        // valid; an append in between refuses it through the catalog's sequence number check.
        let rollback = TableCommit::builder()
            .ident(base.identifier().clone())
            .updates(vec![TableUpdate::SetSnapshotRef {
                ref_name: MAIN_BRANCH.to_string(),
                reference: SnapshotReference::new(
                    older,
                    SnapshotRetention::branch(None, None, None),
                ),
            }])
            .requirements(vec![])
            .build();
        catalog.update_table(rollback).await.unwrap();
        let after = catalog.update_table(commit).await.unwrap();
        assert_eq!(
            after
                .metadata()
                .snapshot_for_ref(TAG)
                .unwrap()
                .snapshot_id(),
            9
        );
        assert!(after.metadata().snapshot_by_id(7).is_none());
        assert_eq!(after.metadata().current_snapshot_id(), Some(older));

        let err = catalog.update_table(held).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::CatalogCommitConflicts);
    }

    #[tokio::test]
    async fn test_rotation_and_a_concurrent_append_by_sequence_number() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let prepared = rotation(&base, 7, &[]).await;
        append(&catalog, &base, "test/other.parquet").await;
        let err = catalog.update_table(prepared).await.unwrap_err();
        assert!(
            err.message().contains("older than last sequence number"),
            "{err}"
        );

        // On format version 3 a snapshot with no parent is refused by its row ids instead.
        let empty = make_v3_minimal_table_in_catalog(&catalog).await;
        let prepared = rotation(&empty, 7, &[]).await;
        append(&catalog, &empty, "test/other.parquet").await;
        let err = catalog.update_table(prepared).await.unwrap_err();
        assert!(err.message().contains("first-row-id is behind"), "{err}");

        // On format version 2 a snapshot with no parent passes the sequence number check.
        let ident =
            TableIdent::from_strs([format!("ns-{}", uuid::Uuid::new_v4()), "v2".into()]).unwrap();
        catalog
            .create_namespace(ident.namespace(), HashMap::new())
            .await
            .unwrap();
        let empty = catalog
            .create_table(
                ident.namespace(),
                TableCreation::builder()
                    .name(ident.name().to_string())
                    .schema(
                        Schema::builder()
                            .with_fields(vec![
                                NestedField::required(1, "x", Type::Primitive(PrimitiveType::Long))
                                    .into(),
                            ])
                            .build()
                            .unwrap(),
                    )
                    .partition_spec((**base.metadata().default_partition_spec()).clone())
                    .format_version(FormatVersion::V2)
                    .build(),
            )
            .await
            .unwrap();
        let prepared = rotation(&empty, 7, &[]).await;
        let TableUpdate::AddSnapshot { snapshot } = &prepared.updates()[0] else {
            panic!("expected add-snapshot");
        };
        assert_eq!(snapshot.parent_snapshot_id(), None);
        let moved = append(&catalog, &empty, "test/other.parquet").await;
        let after = catalog.update_table(prepared).await.unwrap();
        let tagged = after.metadata().snapshot_for_ref(TAG).unwrap();
        assert_eq!(
            tagged.sequence_number(),
            moved
                .metadata()
                .current_snapshot()
                .unwrap()
                .sequence_number()
        );
    }

    #[tokio::test]
    async fn test_removed_snapshot_takes_statistics_added_after_prepare() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let first = catalog
            .update_table(rotation(&base, 7, &[]).await)
            .await
            .unwrap();
        let prepared = rotation(&first, 8, &[7]).await;
        assert!(
            !prepared
                .updates()
                .iter()
                .any(|u| matches!(u, TableUpdate::RemoveStatistics { .. }))
        );
        let tx = Transaction::new(&first);
        let with_stats = tx
            .update_statistics()
            .set_statistics(StatisticsFile {
                snapshot_id: 7,
                statistics_path: "test/stats.puffin".to_string(),
                file_size_in_bytes: 1,
                file_footer_size_in_bytes: 1,
                key_metadata: None,
                blob_metadata: vec![],
            })
            .apply(tx)
            .unwrap()
            .commit(&catalog)
            .await
            .unwrap();
        assert!(with_stats.metadata().statistics_for_snapshot(7).is_some());

        let after = catalog.update_table(prepared).await.unwrap();

        assert!(after.metadata().snapshot_by_id(7).is_none());
        assert!(after.metadata().statistics_for_snapshot(7).is_none());
    }

    #[tokio::test]
    async fn test_remove_snapshots_removes_only_the_named_ids() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let old = base.metadata().current_snapshot_id().unwrap();
        let base = append(&catalog, &base, "test/second.parquet").await;
        // Expiry would drop the tag on the old snapshot, and refuses with gc disabled.
        let tx = Transaction::new(&base);
        let base = tx
            .update_table_properties()
            .set("history.expire.max-ref-age-ms".into(), "1".into())
            .set("gc.enabled".into(), "false".into())
            .apply(tx)
            .unwrap()
            .commit(&catalog)
            .await
            .unwrap();
        let tx = Transaction::new(&base);
        let base = tx
            .manage_snapshots()
            .create_tag("keep", old)
            .apply(tx)
            .unwrap()
            .commit(&catalog)
            .await
            .unwrap();
        let tagged = catalog
            .update_table(rotation(&base, 7, &[]).await)
            .await
            .unwrap();

        let commit = rotation(&tagged, 8, &[7, 42]).await;

        let TableUpdate::RemoveSnapshots { snapshot_ids } = &commit.updates()[2] else {
            panic!("expected remove-snapshots");
        };
        assert_eq!(snapshot_ids, &[7]);
        let after = catalog.update_table(commit).await.unwrap();
        assert_eq!(
            after.metadata().snapshots().count(),
            tagged.metadata().snapshots().count()
        );
        assert!(after.metadata().snapshot_by_id(7).is_none());
        assert_eq!(
            after
                .metadata()
                .snapshot_for_ref("keep")
                .unwrap()
                .snapshot_id(),
            old
        );

        let tx = Transaction::new(&after);
        let err = tx
            .manage_snapshots()
            .remove_snapshots([old])
            .apply(tx)
            .unwrap()
            .prepare_commit()
            .await
            .unwrap_err();
        assert_eq!(
            err.message(),
            format!("Cannot remove snapshot {old}: still referenced by [\"keep\"]")
        );
        let tx = Transaction::new(&after);
        let err = tx
            .manage_snapshots()
            .replace_tag("keep", 8)
            .remove_snapshots([8])
            .apply(tx)
            .unwrap()
            .prepare_commit()
            .await
            .unwrap_err();
        assert!(err.message().contains("still referenced by"), "{err}");
    }

    #[tokio::test]
    async fn test_append_to_main_and_rotation_in_one_commit() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let main = base.metadata().current_snapshot_id();
        let file = DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path("test/next.parquet".to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(1)
            .partition_spec_id(0)
            .partition(Struct::from_iter([Some(Literal::long(300))]))
            .build()
            .unwrap();
        let tx = Transaction::new(&base);
        let tx = tx.fast_append().add_data_files([file]).apply(tx).unwrap();
        let tx = tx
            .fast_append()
            .stage_only()
            .set_snapshot_id(7)
            .set_snapshot_properties(HashMap::from([("rotation".into(), "true".into())]))
            .apply(tx)
            .unwrap();
        let tx = tx.manage_snapshots().create_tag(TAG, 7).apply(tx).unwrap();
        let commit = tx.prepare_commit().await.unwrap();

        assert_eq!(actions(&commit), [
            "add-snapshot",
            "set-snapshot-ref",
            "add-snapshot",
            "set-snapshot-ref"
        ]);
        assert!(
            commit
                .requirements()
                .contains(&TableRequirement::RefSnapshotIdMatch {
                    r#ref: MAIN_BRANCH.to_string(),
                    snapshot_id: main
                })
        );
        let after = catalog.update_table(commit).await.unwrap();
        let head = after.metadata().current_snapshot().unwrap();
        let tagged = after.metadata().snapshot_for_ref(TAG).unwrap();
        assert_eq!(head.parent_snapshot_id(), main);
        assert_eq!(tagged.parent_snapshot_id(), Some(head.snapshot_id()));
        assert_eq!(tagged.sequence_number(), head.sequence_number() + 1);
    }

    #[tokio::test]
    async fn test_each_ref_is_asserted_once_across_actions() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let base = catalog
            .update_table(rotation(&base, 20, &[]).await)
            .await
            .unwrap();
        let main = base.metadata().current_snapshot_id();
        let file = DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path("test/next.parquet".to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(1)
            .partition_spec_id(0)
            .partition(Struct::from_iter([Some(Literal::long(300))]))
            .build()
            .unwrap();
        let tx = Transaction::new(&base);
        let tx = tx.fast_append().add_data_files([file]).apply(tx).unwrap();
        let tx = tx
            .fast_append()
            .stage_only()
            .set_snapshot_id(21)
            .set_snapshot_properties(HashMap::from([("rotation".into(), "true".into())]))
            .apply(tx)
            .unwrap();
        let tx = tx
            .manage_snapshots()
            .replace_tag(TAG, 21)
            .apply(tx)
            .unwrap();
        let tx = tx
            .expire_snapshots()
            .expire_snapshot_ids([20])
            .expire_older_than_ms(0)
            .apply(tx)
            .unwrap();
        let commit = tx.prepare_commit().await.unwrap();

        assert_eq!(commit.requirements(), [
            TableRequirement::UuidMatch {
                uuid: base.metadata().uuid()
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: MAIN_BRANCH.to_string(),
                snapshot_id: main
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: TAG.to_string(),
                snapshot_id: Some(20)
            },
        ]);
        let after = catalog.update_table(commit).await.unwrap();
        assert_eq!(
            after
                .metadata()
                .snapshot_for_ref(TAG)
                .unwrap()
                .snapshot_id(),
            21
        );
        assert!(after.metadata().snapshot_by_id(20).is_none());

        let head = after.metadata().current_snapshot_id().unwrap();
        let tx = Transaction::new(&after);
        let tx = tx
            .manage_snapshots()
            .create_tag("t", head)
            .apply(tx)
            .unwrap();
        let tx = tx
            .manage_snapshots()
            .replace_tag("t", 21)
            .apply(tx)
            .unwrap();
        let commit = tx.prepare_commit().await.unwrap();
        assert_eq!(commit.requirements(), [
            TableRequirement::RefSnapshotIdMatch {
                r#ref: "t".to_string(),
                snapshot_id: None
            },
            TableRequirement::UuidMatch {
                uuid: base.metadata().uuid()
            },
        ]);
        let after = catalog.update_table(commit).await.unwrap();
        assert_eq!(
            after
                .metadata()
                .snapshot_for_ref("t")
                .unwrap()
                .snapshot_id(),
            21
        );
    }

    #[tokio::test]
    async fn test_tag_dropped_by_expiry_and_created_again_asserts_its_base_value() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let head = base.metadata().current_snapshot_id();
        let tagged = catalog
            .update_table(rotation(&base, 7, &[]).await)
            .await
            .unwrap();
        let tx = Transaction::new(&tagged);
        let aged = tx
            .manage_snapshots()
            .set_max_ref_age_ms(TAG, 1)
            .apply(tx)
            .unwrap()
            .commit(&catalog)
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;

        let tx = Transaction::new(&aged);
        let tx = tx
            .expire_snapshots()
            .expire_older_than_ms(0)
            .apply(tx)
            .unwrap();
        let tx = tx
            .manage_snapshots()
            .create_tag(TAG, head.unwrap())
            .apply(tx)
            .unwrap();
        let commit = tx.prepare_commit().await.unwrap();

        assert_eq!(actions(&commit), [
            "remove-snapshot-ref",
            "set-snapshot-ref"
        ]);
        assert_eq!(commit.requirements(), [
            TableRequirement::UuidMatch {
                uuid: base.metadata().uuid()
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: MAIN_BRANCH.to_string(),
                snapshot_id: head
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: TAG.to_string(),
                snapshot_id: Some(7)
            },
        ]);
        let after = catalog.update_table(commit).await.unwrap();
        assert_eq!(
            after
                .metadata()
                .snapshot_for_ref(TAG)
                .map(|s| s.snapshot_id()),
            head
        );
    }

    #[tokio::test]
    async fn test_tag_changes_follow_java_preconditions() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let main = base.metadata().current_snapshot_id().unwrap();
        let tagged = catalog
            .update_table(rotation(&base, 7, &[]).await)
            .await
            .unwrap();
        let refuse =
            |table: &Table, f: fn(super::ManageSnapshotsAction) -> super::ManageSnapshotsAction| {
                let tx = Transaction::new(table);
                let tx = f(tx.manage_snapshots()).apply(tx).unwrap();
                async move { tx.prepare_commit().await.unwrap_err() }
            };

        let err = refuse(&tagged, |a| a.create_tag(TAG, 7)).await;
        assert_eq!(err.message(), "Ref authority already exists");
        let err = refuse(&base, |a| a.replace_tag(TAG, 7)).await;
        assert_eq!(err.message(), "Tag does not exist: authority");
        let err = refuse(&tagged, |a| a.replace_tag(MAIN_BRANCH, 7)).await;
        assert_eq!(err.message(), "Ref main is a branch not a tag");
        let err = refuse(&tagged, |a| a.replace_tag(TAG, 42)).await;
        assert_eq!(err.kind(), ErrorKind::DataInvalid);

        let tx = Transaction::new(&tagged);
        let commit = tx
            .manage_snapshots()
            .replace_tag(TAG, main)
            .apply(tx)
            .unwrap()
            .prepare_commit()
            .await
            .unwrap();
        assert_eq!(actions(&commit), ["set-snapshot-ref"]);
        assert_eq!(commit.requirements(), [
            TableRequirement::RefSnapshotIdMatch {
                r#ref: TAG.to_string(),
                snapshot_id: Some(7)
            },
            TableRequirement::UuidMatch {
                uuid: base.metadata().uuid()
            },
        ]);
    }

    #[tokio::test]
    async fn test_a_tag_named_main_is_refused_on_a_table_without_main() {
        let catalog = new_memory_catalog().await;
        let empty = make_v3_minimal_table_in_catalog(&catalog).await;
        assert!(!empty.metadata().refs.contains_key(MAIN_BRANCH));
        let tx = Transaction::new(&empty);
        let tx = tx
            .fast_append()
            .stage_only()
            .set_snapshot_id(5)
            .add_data_files([data_file("test/staged.parquet")])
            .apply(tx)
            .unwrap();

        let err = tx
            .manage_snapshots()
            .create_tag(MAIN_BRANCH, 5)
            .apply(tx)
            .unwrap()
            .prepare_commit()
            .await
            .unwrap_err();

        assert_eq!(
            err.message(),
            "Cannot create a tag named main: main is the table's current branch"
        );
    }

    #[tokio::test]
    async fn test_max_ref_age_is_set_at_the_base_value_and_kept_by_replace_tag() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let tagged = catalog
            .update_table(rotation(&base, 7, &[]).await)
            .await
            .unwrap();
        let tx = Transaction::new(&tagged);
        let commit = tx
            .manage_snapshots()
            .set_max_ref_age_ms(TAG, 86_400_000)
            .apply(tx)
            .unwrap()
            .prepare_commit()
            .await
            .unwrap();
        assert_eq!(
            commit.requirements()[0],
            TableRequirement::RefSnapshotIdMatch {
                r#ref: TAG.to_string(),
                snapshot_id: Some(7)
            }
        );
        let aged = catalog.update_table(commit).await.unwrap();
        let retention = SnapshotRetention::Tag {
            max_ref_age_ms: Some(86_400_000),
        };
        assert_eq!(aged.metadata().refs[TAG].retention, retention);

        let after = catalog
            .update_table(rotation(&aged, 8, &[7]).await)
            .await
            .unwrap();
        assert_eq!(
            after.metadata().refs[TAG],
            SnapshotReference::new(8, retention)
        );

        let tx = Transaction::new(&after);
        let err = tx
            .manage_snapshots()
            .set_max_ref_age_ms("absent", 1)
            .apply(tx)
            .unwrap()
            .prepare_commit()
            .await
            .unwrap_err();
        assert_eq!(err.message(), "Ref does not exist: absent");
        for age in [0, -1] {
            let tx = Transaction::new(&after);
            let err = tx
                .manage_snapshots()
                .set_max_ref_age_ms(TAG, age)
                .apply(tx)
                .unwrap()
                .prepare_commit()
                .await
                .unwrap_err();
            assert_eq!(
                err.message(),
                format!("Max reference age must be greater than 0, got {age}")
            );
        }
    }

    #[tokio::test]
    async fn test_snapshot_id_already_in_the_table_is_refused() {
        let catalog = new_memory_catalog().await;
        let base = table_with_one_append(&catalog).await;
        let main = base.metadata().current_snapshot_id().unwrap();
        let tx = Transaction::new(&base);
        let err = tx
            .fast_append()
            .stage_only()
            .set_snapshot_id(main)
            .set_snapshot_properties(HashMap::from([("k".into(), "v".into())]))
            .apply(tx)
            .unwrap()
            .prepare_commit()
            .await
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DataInvalid);
        assert!(err.message().contains("already has it"), "{err}");
        let tx = Transaction::new(&base);
        let err = tx
            .fast_append()
            .stage_only()
            .set_snapshot_id(-1)
            .set_snapshot_properties(HashMap::from([("k".into(), "v".into())]))
            .apply(tx)
            .unwrap()
            .prepare_commit()
            .await
            .unwrap_err();
        assert!(err.message().contains("no snapshot"), "{err}");
    }
}
