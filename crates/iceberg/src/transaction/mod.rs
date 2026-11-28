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

//! This module contains transaction api.
//!
//! The transaction API enables changes to be made to an existing table.
//!
//! Note that this may also have side effects, such as producing new manifest
//! files.
//!
//! Below is a basic example using the "fast-append" action:
//!
//! ```ignore
//! use iceberg::transaction::{ApplyTransactionAction, Transaction};
//! use iceberg::Catalog;
//!
//! // Create a transaction.
//! let tx = Transaction::new(my_table);
//!
//! // Create a `FastAppendAction` which will not rewrite or append
//! // to existing metadata. This will create a new manifest.
//! let action = tx.fast_append().add_data_files(my_data_files);
//!
//! // Apply the fast-append action to the given transaction, returning
//! // the newly updated `Transaction`.
//! let tx = action.apply(tx).unwrap();
//!
//!
//! // End the transaction by committing to an `iceberg::Catalog`
//! // implementation. This will cause a table update to occur.
//! let table = tx
//!     .commit(&some_catalog_impl)
//!     .await
//!     .unwrap();
//! ```

/// The `ApplyTransactionAction` trait provides an `apply` method
/// that allows users to apply a transaction action to a `Transaction`.
mod action;

pub use action::*;
mod append;
mod expire_snapshots;
mod manage_snapshots;
mod overwrite;
mod row_delta;
mod row_level;
#[cfg(test)]
mod row_level_tests;
mod snapshot;
mod sort_order;
mod update_location;
mod update_properties;
mod update_schema;
mod update_statistics;
mod upgrade_format_version;

use std::sync::Arc;
use std::time::Duration;

use backon::{BackoffBuilder, ExponentialBackoff, ExponentialBuilder, RetryableWithContext};
pub use update_schema::AddColumn;

use crate::error::Result;
use crate::spec::{MAIN_BRANCH, SortOrder, TableMetadata, TableProperties, UnboundPartitionSpec};
use crate::table::Table;
use crate::transaction::action::BoxedTransactionAction;
pub use crate::transaction::append::FastAppendAction;
pub use crate::transaction::expire_snapshots::ExpireSnapshotsAction;
pub use crate::transaction::manage_snapshots::ManageSnapshotsAction;
pub use crate::transaction::overwrite::OverwriteAction;
pub use crate::transaction::row_delta::RowDeltaAction;
pub use crate::transaction::sort_order::ReplaceSortOrderAction;
pub use crate::transaction::update_location::UpdateLocationAction;
pub use crate::transaction::update_properties::UpdatePropertiesAction;
pub use crate::transaction::update_schema::UpdateSchemaAction;
pub use crate::transaction::update_statistics::UpdateStatisticsAction;
pub use crate::transaction::upgrade_format_version::UpgradeFormatVersionAction;
use crate::{Catalog, Error, ErrorKind, TableCommit, TableRequirement, TableUpdate};

/// Table transaction.
#[derive(Clone)]
pub struct Transaction {
    table: Table,
    actions: Vec<BoxedTransactionAction>,
}

impl Transaction {
    /// Creates a new transaction.
    pub fn new(table: &Table) -> Self {
        Self {
            table: table.clone(),
            actions: vec![],
        }
    }

    fn update_table_metadata(table: Table, updates: &[TableUpdate]) -> Result<Table> {
        let mut metadata_builder = table.metadata().clone().into_builder(None);
        for update in updates {
            metadata_builder = update.clone().apply(metadata_builder)?;
        }

        Ok(table.with_metadata(Arc::new(metadata_builder.build()?.metadata)))
    }

    /// Applies an [`ActionCommit`] to the given [`Table`], returning a new [`Table`] with updated metadata.
    /// Also appends any derived [`TableUpdate`]s and [`TableRequirement`]s to the provided vectors.
    fn apply(
        table: Table,
        mut action_commit: ActionCommit,
        existing_updates: &mut Vec<TableUpdate>,
        existing_requirements: &mut Vec<TableRequirement>,
    ) -> Result<Table> {
        let updates = action_commit.take_updates();
        let requirements = action_commit.take_requirements();

        for requirement in &requirements {
            requirement.check(Some(table.metadata()))?;
        }

        let updated_table = Self::update_table_metadata(table, &updates)?;

        existing_updates.extend(updates);
        Self::merge_requirements(existing_requirements, requirements);

        Ok(updated_table)
    }

    // One requirement per value; build_commit then gives it the base's value.
    fn merge_requirements(
        existing_requirements: &mut Vec<TableRequirement>,
        requirements: Vec<TableRequirement>,
    ) {
        for requirement in requirements {
            if !existing_requirements
                .iter()
                .any(|existing| Self::asserts_same_value(existing, &requirement))
            {
                existing_requirements.push(requirement);
            }
        }
    }

    fn asserts_same_value(left: &TableRequirement, right: &TableRequirement) -> bool {
        match (left, right) {
            (
                TableRequirement::RefSnapshotIdMatch { r#ref: left, .. },
                TableRequirement::RefSnapshotIdMatch { r#ref: right, .. },
            ) => left == right,
            _ => std::mem::discriminant(left) == std::mem::discriminant(right),
        }
    }

    /// Sets table to a new version.
    pub fn upgrade_table_version(&self) -> UpgradeFormatVersionAction {
        UpgradeFormatVersionAction::new()
    }

    /// Update table's property.
    pub fn update_table_properties(&self) -> UpdatePropertiesAction {
        UpdatePropertiesAction::new()
    }

    /// Creates an update schema action.
    pub fn update_schema(&self) -> UpdateSchemaAction {
        UpdateSchemaAction::new()
    }

    /// Creates a fast append action.
    pub fn fast_append(&self) -> FastAppendAction {
        FastAppendAction::new()
    }

    /// Creates an overwrite action: delete live data files and add new ones in one snapshot.
    pub fn overwrite(&self) -> OverwriteAction {
        OverwriteAction::new()
    }

    /// Creates a row delta action: add data files and delete files in one snapshot.
    pub fn row_delta(&self) -> RowDeltaAction {
        RowDeltaAction::new()
    }

    /// Creates replace sort order action.
    pub fn replace_sort_order(&self) -> ReplaceSortOrderAction {
        ReplaceSortOrderAction::new()
    }

    /// Set the location of table
    pub fn update_location(&self) -> UpdateLocationAction {
        UpdateLocationAction::new()
    }

    /// Update the statistics of table
    pub fn update_statistics(&self) -> UpdateStatisticsAction {
        UpdateStatisticsAction::new()
    }

    /// Expire snapshots from the table metadata.
    pub fn expire_snapshots(&self) -> ExpireSnapshotsAction {
        ExpireSnapshotsAction::new()
    }

    /// Create or move tags.
    pub fn manage_snapshots(&self) -> ManageSnapshotsAction {
        ManageSnapshotsAction::new()
    }

    /// Commit transaction.
    pub async fn commit(self, catalog: &dyn Catalog) -> Result<Table> {
        if self.actions.is_empty() {
            // nothing to commit
            return Ok(self.table);
        }

        let table_props = self.table.metadata().table_properties();

        let backoff = Self::build_backoff(table_props)?;
        let tx = self;

        (|mut tx: Transaction| async {
            let result = tx.do_commit(catalog).await;
            (tx, result)
        })
        .retry(backoff)
        .sleep(tokio::time::sleep)
        .context(tx)
        .when(|e| e.retryable())
        .await
        .1
    }

    /// Builds the commit against the base table with no reload; send it once with
    /// [`Catalog::update_table`].
    ///
    /// The catalog checks only the requirements the actions emit, plus the base table's uuid.
    /// A property, location, statistics or format version update pins nothing else, so it still
    /// applies after another writer's commit; pin the base with [`TableCommit::add_requirement`]
    /// and [`TableRequirement::RefSnapshotIdMatch`]. The manifests it writes are orphaned if the
    /// commit is never applied, and a commit conflict after an unknown outcome does not prove
    /// that an earlier send failed.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::PreconditionFailed`] if the table is read-only, the transaction has no
    /// actions, or a fast append has a fixed commit uuid, whose manifests a second build would
    /// overwrite. Errors from building the actions, such as schema validation or I/O, are
    /// returned as they are.
    pub async fn prepare_commit(self) -> Result<TableCommit> {
        if self.table.readonly() {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "Cannot modify a read-only table",
            )
            .with_context("table", self.table.identifier().to_string()));
        }
        if self.actions.is_empty() {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "Cannot prepare a commit without actions",
            ));
        }
        if self
            .actions
            .iter()
            .any(|action| action.has_fixed_commit_uuid())
        {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "Cannot prepare a commit for an action with a fixed commit uuid",
            ));
        }
        let mut commit = self.build_commit().await?;
        let uuid = self.table.metadata().uuid();
        if !commit
            .requirements()
            .iter()
            .any(|r| matches!(r, TableRequirement::UuidMatch { .. }))
        {
            commit.add_requirement(TableRequirement::UuidMatch { uuid });
        }
        Ok(commit)
    }

    /// Builds the commit that creates a staged table together with the transaction's changes,
    /// as a REST create transaction sends it.
    ///
    /// The base table must be one a catalog staged without creating it, so it has no metadata
    /// location. The commit asserts only that the table does not exist. Its updates rebuild the
    /// staged metadata, uuid included, as Java's `RESTSessionCatalog.createChanges`, followed by
    /// the actions' updates. Send it with [`Catalog::update_table`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::PreconditionFailed`] if the base table has a metadata location, and every
    /// error of [`Transaction::prepare_commit`].
    pub async fn prepare_create_commit(self) -> Result<TableCommit> {
        if self.table.metadata_location().is_some() {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "Cannot prepare a create commit for a table that has a metadata location",
            )
            .with_context("table", self.table.identifier().to_string()));
        }
        let mut updates = Self::create_changes(self.table.metadata());
        let ident = self.table.identifier().to_owned();
        updates.extend(self.prepare_commit().await?.take_updates());
        Ok(TableCommit::builder()
            .ident(ident)
            .updates(updates)
            .requirements(vec![TableRequirement::NotExist])
            .build())
    }

    fn create_changes(metadata: &TableMetadata) -> Vec<TableUpdate> {
        let spec = metadata.default_partition_spec();
        let spec = if spec.is_unpartitioned() {
            UnboundPartitionSpec::builder().with_spec_id(0).build()
        } else {
            spec.as_ref().clone().into_unbound()
        };
        let sort_order = metadata.default_sort_order();
        let sort_order = if sort_order.is_unsorted() {
            SortOrder::unsorted_order()
        } else {
            sort_order.as_ref().clone()
        };
        let mut changes = vec![
            TableUpdate::AssignUuid {
                uuid: metadata.uuid(),
            },
            TableUpdate::UpgradeFormatVersion {
                format_version: metadata.format_version(),
            },
            TableUpdate::AddSchema {
                schema: metadata.current_schema().as_ref().clone(),
            },
            TableUpdate::SetCurrentSchema { schema_id: -1 },
            TableUpdate::AddSpec { spec },
            TableUpdate::SetDefaultSpec { spec_id: -1 },
            TableUpdate::AddSortOrder { sort_order },
            TableUpdate::SetDefaultSortOrder { sort_order_id: -1 },
            TableUpdate::SetLocation {
                location: metadata.location().to_string(),
            },
        ];
        if !metadata.properties().is_empty() {
            changes.push(TableUpdate::SetProperties {
                updates: metadata.properties().clone(),
            });
        }
        changes
    }

    async fn build_commit(&self) -> Result<TableCommit> {
        let mut current_table = self.table.clone();
        let mut updates = vec![];
        let mut requirements = vec![];
        // Row-level actions (the ones that refuse a rebase) record the schema they were built on.
        let mut after_row_level = false;
        let mut has_row_level = false;
        let mut snapshot_actions = 0;
        for action in &self.actions {
            let schema_before = current_table.metadata().current_schema_id();
            let updates_before = updates.len();
            let action_commit = Arc::clone(action).commit(&current_table).await?;
            // apply action commit to current_table
            current_table = Self::apply(
                current_table,
                action_commit,
                &mut updates,
                &mut requirements,
            )?;
            if after_row_level && current_table.metadata().current_schema_id() != schema_before {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    "A schema change must come before an overwrite or row delta in the same transaction",
                ));
            }
            after_row_level |= action.refuses_rebase();
            has_row_level |= action.refuses_rebase();
            // A staged snapshot leaves main, the base of the row-level action, unchanged.
            let action_updates = &updates[updates_before..];
            if action_updates
                .iter()
                .any(|u| matches!(u, TableUpdate::AddSnapshot { .. }))
                && action_updates.iter().any(|u| {
                    matches!(u, TableUpdate::SetSnapshotRef { ref_name, .. } if ref_name == MAIN_BRANCH)
                })
            {
                snapshot_actions += 1;
            }
            if has_row_level && snapshot_actions > 1 {
                return Err(Error::new(
                    ErrorKind::PreconditionFailed,
                    "An overwrite or row delta cannot share a transaction with another action that moves main",
                ));
            }
        }

        let requirements = Self::at_base(&self.table, requirements);
        Ok(TableCommit::builder()
            .ident(self.table.identifier().to_owned())
            .updates(updates)
            .requirements(requirements)
            .build())
    }

    // The catalog checks against the base, so each requirement takes the base's value.
    fn at_base(base: &Table, requirements: Vec<TableRequirement>) -> Vec<TableRequirement> {
        let base = base.metadata();
        requirements
            .into_iter()
            .map(|requirement| match requirement {
                TableRequirement::NotExist => TableRequirement::NotExist,
                TableRequirement::UuidMatch { .. } => {
                    TableRequirement::UuidMatch { uuid: base.uuid() }
                }
                TableRequirement::RefSnapshotIdMatch { r#ref, .. } => {
                    let snapshot_id = base.snapshot_for_ref(&r#ref).map(|s| s.snapshot_id());
                    TableRequirement::RefSnapshotIdMatch { r#ref, snapshot_id }
                }
                TableRequirement::LastAssignedFieldIdMatch { .. } => {
                    TableRequirement::LastAssignedFieldIdMatch {
                        last_assigned_field_id: base.last_column_id(),
                    }
                }
                TableRequirement::CurrentSchemaIdMatch { .. } => {
                    TableRequirement::CurrentSchemaIdMatch {
                        current_schema_id: base.current_schema_id(),
                    }
                }
                TableRequirement::LastAssignedPartitionIdMatch { .. } => {
                    TableRequirement::LastAssignedPartitionIdMatch {
                        last_assigned_partition_id: base.last_partition_id(),
                    }
                }
                TableRequirement::DefaultSpecIdMatch { .. } => {
                    TableRequirement::DefaultSpecIdMatch {
                        default_spec_id: base.default_partition_spec_id(),
                    }
                }
                TableRequirement::DefaultSortOrderIdMatch { .. } => {
                    TableRequirement::DefaultSortOrderIdMatch {
                        default_sort_order_id: base.default_sort_order_id(),
                    }
                }
            })
            .collect()
    }

    fn build_backoff(props: TableProperties<'_>) -> Result<ExponentialBackoff> {
        Ok(ExponentialBuilder::new()
            .with_min_delay(Duration::from_millis(props.commit_min_retry_wait_ms()?))
            .with_max_delay(Duration::from_millis(props.commit_max_retry_wait_ms()?))
            .with_total_delay(Some(Duration::from_millis(
                props.commit_total_retry_timeout_ms()?,
            )))
            .with_max_times(props.commit_num_retries()?)
            .with_factor(2.0)
            .build())
    }

    async fn do_commit(&mut self, catalog: &dyn Catalog) -> Result<Table> {
        let refreshed = catalog.load_table(self.table.identifier()).await?;

        if self.table.metadata() != refreshed.metadata()
            || self.table.metadata_location() != refreshed.metadata_location()
        {
            if self.actions.iter().any(|action| action.refuses_rebase()) {
                return Err(Error::new(
                    ErrorKind::CatalogCommitConflicts,
                    "The table changed since the transaction was built, and an overwrite or row delta is not re-applied to a newer version; build the transaction again on the reloaded table",
                )
                .with_retryable(false));
            }
            // current base is stale, use refreshed as base and re-apply transaction actions
            self.table = refreshed.clone();
        }

        let table_commit = self.build_commit().await?;

        catalog.update_table(table_commit).await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs::File;
    use std::io::BufReader;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::catalog::MockCatalog;
    use crate::io::FileIO;
    use crate::memory::tests::new_memory_catalog;
    use crate::spec::{
        DataContentType, DataFileBuilder, DataFileFormat, Literal, MAIN_BRANCH, Struct,
        TableMetadata, TableProperties,
    };
    use crate::table::Table;
    use crate::test_utils::{make_encrypted_table, test_runtime};
    use crate::transaction::{ApplyTransactionAction, Transaction};
    use crate::{
        Catalog, Error, ErrorKind, TableCreation, TableIdent, TableRequirement, TableUpdate,
    };

    pub fn make_v1_table() -> Table {
        let file = File::open(format!(
            "{}/testdata/table_metadata/{}",
            env!("CARGO_MANIFEST_DIR"),
            "TableMetadataV1Valid.json"
        ))
        .unwrap();
        let reader = BufReader::new(file);
        let resp = serde_json::from_reader::<_, TableMetadata>(reader).unwrap();

        Table::builder()
            .metadata(resp)
            .metadata_location("s3://bucket/test/location/metadata/v1.json")
            .identifier(TableIdent::from_strs(["ns1", "test1"]).unwrap())
            .file_io(FileIO::new_with_memory())
            .runtime(test_runtime())
            .build()
            .unwrap()
    }

    pub fn make_v2_table() -> Table {
        let file = File::open(format!(
            "{}/testdata/table_metadata/{}",
            env!("CARGO_MANIFEST_DIR"),
            "TableMetadataV2Valid.json"
        ))
        .unwrap();
        let reader = BufReader::new(file);
        let resp = serde_json::from_reader::<_, TableMetadata>(reader).unwrap();

        Table::builder()
            .metadata(resp)
            .metadata_location("s3://bucket/test/location/metadata/v1.json")
            .identifier(TableIdent::from_strs(["ns1", "test1"]).unwrap())
            .file_io(FileIO::new_with_memory())
            .runtime(test_runtime())
            .build()
            .unwrap()
    }

    pub fn make_v2_minimal_table() -> Table {
        let file = File::open(format!(
            "{}/testdata/table_metadata/{}",
            env!("CARGO_MANIFEST_DIR"),
            "TableMetadataV2ValidMinimal.json"
        ))
        .unwrap();
        let reader = BufReader::new(file);
        let resp = serde_json::from_reader::<_, TableMetadata>(reader).unwrap();

        Table::builder()
            .metadata(resp)
            .metadata_location("s3://bucket/test/location/metadata/v1.json")
            .identifier(TableIdent::from_strs(["ns1", "test1"]).unwrap())
            .file_io(FileIO::new_with_memory())
            .runtime(test_runtime())
            .build()
            .unwrap()
    }

    pub(crate) async fn make_v3_minimal_table_in_catalog(catalog: &impl Catalog) -> Table {
        let table_ident =
            TableIdent::from_strs([format!("ns1-{}", uuid::Uuid::new_v4()), "test1".to_string()])
                .unwrap();

        catalog
            .create_namespace(table_ident.namespace(), HashMap::new())
            .await
            .unwrap();

        let file = File::open(format!(
            "{}/testdata/table_metadata/{}",
            env!("CARGO_MANIFEST_DIR"),
            "TableMetadataV3ValidMinimal.json"
        ))
        .unwrap();
        let reader = BufReader::new(file);
        let base_metadata = serde_json::from_reader::<_, TableMetadata>(reader).unwrap();

        let table_creation = TableCreation::builder()
            .schema((**base_metadata.current_schema()).clone())
            .partition_spec((**base_metadata.default_partition_spec()).clone())
            .sort_order((**base_metadata.default_sort_order()).clone())
            .name(table_ident.name().to_string())
            .format_version(crate::spec::FormatVersion::V3)
            .build();

        catalog
            .create_table(table_ident.namespace(), table_creation)
            .await
            .unwrap()
    }

    /// Helper function to create a test table with retry properties
    pub(super) fn setup_test_table(num_retries: &str) -> Table {
        let table = make_v2_table();

        // Set retry properties
        let mut props = HashMap::new();
        props.insert("commit.retry.min-wait-ms".to_string(), "10".to_string());
        props.insert("commit.retry.max-wait-ms".to_string(), "100".to_string());
        props.insert(
            "commit.retry.total-timeout-ms".to_string(),
            "1000".to_string(),
        );
        props.insert(
            "commit.retry.num-retries".to_string(),
            num_retries.to_string(),
        );

        // Update table properties
        let metadata = table
            .metadata()
            .clone()
            .into_builder(None)
            .set_properties(props)
            .unwrap()
            .build()
            .unwrap()
            .metadata;

        table.with_metadata(Arc::new(metadata))
    }

    /// Helper function to create a transaction with a simple update action
    fn create_test_transaction(table: &Table) -> Transaction {
        let tx = Transaction::new(table);
        tx.update_table_properties()
            .set("test.key".to_string(), "test.value".to_string())
            .apply(tx)
            .unwrap()
    }

    /// Helper function to set up a mock catalog with retryable errors
    fn setup_mock_catalog_with_retryable_errors(
        success_after_attempts: Option<u32>,
        expected_calls: usize,
    ) -> MockCatalog {
        let mut mock_catalog = MockCatalog::new();

        mock_catalog
            .expect_load_table()
            .returning_st(|_| Box::pin(async move { Ok(make_v2_table()) }));

        let attempts = AtomicU32::new(0);
        mock_catalog
            .expect_update_table()
            .times(expected_calls)
            .returning_st(move |_| {
                if let Some(success_after_attempts) = success_after_attempts {
                    attempts.fetch_add(1, Ordering::SeqCst);
                    if attempts.load(Ordering::SeqCst) <= success_after_attempts {
                        Box::pin(async move {
                            Err(
                                Error::new(ErrorKind::CatalogCommitConflicts, "Commit conflict")
                                    .with_retryable(true),
                            )
                        })
                    } else {
                        Box::pin(async move { Ok(make_v2_table()) })
                    }
                } else {
                    // Always fail with retryable error
                    Box::pin(async move {
                        Err(
                            Error::new(ErrorKind::CatalogCommitConflicts, "Commit conflict")
                                .with_retryable(true),
                        )
                    })
                }
            });

        mock_catalog
    }

    /// Helper function to set up a mock catalog with non-retryable error
    fn setup_mock_catalog_with_non_retryable_error() -> MockCatalog {
        let mut mock_catalog = MockCatalog::new();

        mock_catalog
            .expect_load_table()
            .returning_st(|_| Box::pin(async move { Ok(make_v2_table()) }));

        mock_catalog
            .expect_update_table()
            .times(1) // Should only be called once since error is not retryable
            .returning_st(move |_| {
                Box::pin(async move {
                    Err(Error::new(ErrorKind::Unexpected, "Non-retryable error")
                        .with_retryable(false))
                })
            });

        mock_catalog
    }

    #[tokio::test]
    async fn test_commit_retryable_error() {
        // Create a test table with retry properties
        let table = setup_test_table("3");

        // Create a transaction with a simple update action
        let tx = create_test_transaction(&table);

        // Create a mock catalog that fails twice then succeeds
        let mock_catalog = setup_mock_catalog_with_retryable_errors(Some(2), 3);

        // Commit the transaction
        let result = tx.commit(&mock_catalog).await;

        // Verify the result
        assert!(result.is_ok(), "Transaction should eventually succeed");
    }

    #[tokio::test]
    async fn test_commit_non_retryable_error() {
        // Create a test table with retry properties
        let table = setup_test_table("3");

        // Create a transaction with a simple update action
        let tx = create_test_transaction(&table);

        // Create a mock catalog that fails with non-retryable error
        let mock_catalog = setup_mock_catalog_with_non_retryable_error();

        // Commit the transaction
        let result = tx.commit(&mock_catalog).await;

        // Verify the result
        assert!(result.is_err(), "Transaction should fail immediately");
        if let Err(err) = result {
            assert_eq!(err.kind(), ErrorKind::Unexpected);
            assert_eq!(err.message(), "Non-retryable error");
            assert!(!err.retryable(), "Error should not be retryable");
        }
    }

    #[tokio::test]
    async fn test_commit_max_retries_exceeded() {
        // Create a test table with retry properties (only allow 2 retries)
        let table = setup_test_table("2");

        // Create a transaction with a simple update action
        let tx = create_test_transaction(&table);

        // Create a mock catalog that always fails with retryable error
        let mock_catalog = setup_mock_catalog_with_retryable_errors(None, 3); // Initial attempt + 2 retries = 3 total attempts

        // Commit the transaction
        let result = tx.commit(&mock_catalog).await;

        // Verify the result
        assert!(result.is_err(), "Transaction should fail after max retries");
        if let Err(err) = result {
            assert_eq!(err.kind(), ErrorKind::CatalogCommitConflicts);
            assert_eq!(err.message(), "Commit conflict");
            assert!(err.retryable(), "Error should be retryable");
        }
    }

    /// A transaction on `table` that fast-appends one data file at `path`.
    fn append_transaction(table: &Table, path: &str) -> Transaction {
        let file = DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path(path.to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(1)
            .partition_spec_id(table.metadata().default_partition_spec_id())
            .partition(Struct::from_iter([Some(Literal::long(300))]))
            .build()
            .unwrap();
        let tx = Transaction::new(table);
        tx.fast_append()
            .add_data_files(vec![file])
            .apply(tx)
            .unwrap()
    }

    #[tokio::test]
    async fn test_prepared_commit_refused_when_stale_where_commit_lands() {
        let catalog = new_memory_catalog().await;
        let empty = make_v3_minimal_table_in_catalog(&catalog).await;
        let base = append_transaction(&empty, "test/base.parquet")
            .commit(&catalog)
            .await
            .unwrap();
        let stale = append_transaction(&base, "test/late.parquet");
        let prepared = stale.clone().prepare_commit().await.unwrap();
        let b = append_transaction(&base, "test/b.parquet")
            .commit(&catalog)
            .await
            .unwrap();
        let b_id = b.metadata().current_snapshot_id().unwrap();

        let err = catalog.update_table(prepared).await.unwrap_err();

        assert_eq!(err.kind(), ErrorKind::CatalogCommitConflicts);
        let head = catalog.load_table(base.identifier()).await.unwrap();
        assert_eq!(head.metadata().current_snapshot_id(), Some(b_id));

        let landed = stale.commit(&catalog).await.unwrap();
        let landed_head = landed.metadata().current_snapshot().unwrap();
        assert_ne!(landed_head.snapshot_id(), b_id);
        assert_eq!(landed_head.parent_snapshot_id(), Some(b_id));
    }

    #[tokio::test]
    async fn test_commit_prepared_on_a_stale_table_pins_its_snapshot_and_is_refused() {
        let catalog = new_memory_catalog().await;
        let empty = make_v3_minimal_table_in_catalog(&catalog).await;
        let base = append_transaction(&empty, "test/base.parquet")
            .commit(&catalog)
            .await
            .unwrap();
        let base_id = base.metadata().current_snapshot_id().unwrap();
        let b = append_transaction(&base, "test/b.parquet")
            .commit(&catalog)
            .await
            .unwrap();

        let prepared = append_transaction(&base, "test/late.parquet")
            .prepare_commit()
            .await
            .unwrap();

        assert!(
            prepared
                .requirements()
                .contains(&TableRequirement::RefSnapshotIdMatch {
                    r#ref: MAIN_BRANCH.to_string(),
                    snapshot_id: Some(base_id),
                })
        );
        let err = catalog.update_table(prepared).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::CatalogCommitConflicts);
        let head = catalog.load_table(base.identifier()).await.unwrap();
        assert_eq!(
            head.metadata().current_snapshot_id(),
            b.metadata().current_snapshot_id()
        );
    }

    #[tokio::test]
    async fn test_prepared_commit_pins_base_snapshot_and_keeps_added_requirements() {
        let catalog = new_memory_catalog().await;
        let empty = make_v3_minimal_table_in_catalog(&catalog).await;
        let base = append_transaction(&empty, "test/base.parquet")
            .commit(&catalog)
            .await
            .unwrap();
        let base_id = base.metadata().current_snapshot_id().unwrap();

        let mut prepared = append_transaction(&base, "test/a.parquet")
            .prepare_commit()
            .await
            .unwrap();
        assert_eq!(prepared.requirements(), [
            TableRequirement::UuidMatch {
                uuid: base.metadata().uuid()
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: MAIN_BRANCH.to_string(),
                snapshot_id: Some(base_id)
            },
        ]);

        let added = TableRequirement::RefSnapshotIdMatch {
            r#ref: "audit".to_string(),
            snapshot_id: None,
        };
        prepared.add_requirement(added.clone());
        assert_eq!(prepared.requirements().last(), Some(&added));
        assert_eq!(prepared.requirements().len(), 3);
    }

    #[tokio::test]
    async fn test_two_fast_appends_assert_main_once_at_its_base_value() {
        let catalog = new_memory_catalog().await;
        let empty = make_v3_minimal_table_in_catalog(&catalog).await;
        let base = append_transaction(&empty, "test/base.parquet")
            .commit(&catalog)
            .await
            .unwrap();
        let base_id = base.metadata().current_snapshot_id();
        let tx = append_transaction(&base, "test/1.parquet");
        let file = DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path("test/2.parquet".to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(1)
            .partition_spec_id(0)
            .partition(Struct::from_iter([Some(Literal::long(300))]))
            .build()
            .unwrap();
        let tx = tx.fast_append().add_data_files([file]).apply(tx).unwrap();

        let prepared = tx.prepare_commit().await.unwrap();

        assert_eq!(prepared.requirements(), [
            TableRequirement::UuidMatch {
                uuid: base.metadata().uuid()
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: MAIN_BRANCH.to_string(),
                snapshot_id: base_id
            },
        ]);
        let table = catalog.update_table(prepared).await.unwrap();
        let head = table.metadata().current_snapshot().unwrap();
        let parent = table
            .metadata()
            .snapshot_by_id(head.parent_snapshot_id().unwrap())
            .unwrap();
        assert_eq!(parent.parent_snapshot_id(), base_id);
    }

    /// Moves main to `snapshot_id` and asserts nothing, as a rollback that pins no base would.
    struct MoveMainUnasserted(i64);

    #[async_trait::async_trait]
    impl crate::transaction::TransactionAction for MoveMainUnasserted {
        async fn commit(
            self: Arc<Self>,
            _table: &Table,
        ) -> crate::Result<crate::transaction::ActionCommit> {
            Ok(crate::transaction::ActionCommit::new(
                vec![TableUpdate::SetSnapshotRef {
                    ref_name: MAIN_BRANCH.to_string(),
                    reference: crate::spec::SnapshotReference::new(
                        self.0,
                        crate::spec::SnapshotRetention::branch(None, None, None),
                    ),
                }],
                vec![],
            ))
        }

        fn has_fixed_commit_uuid(&self) -> bool {
            false
        }

        fn refuses_rebase(&self) -> bool {
            false
        }
    }

    #[tokio::test]
    async fn test_a_requirement_first_emitted_after_a_change_takes_the_base_value() {
        let table = make_v2_table();
        let base_main = table.metadata().current_snapshot_id();
        let older = 3051729675574597004;
        let tx = Transaction::new(&table);
        let tx = MoveMainUnasserted(older).apply(tx).unwrap();
        let tx = tx
            .expire_snapshots()
            .expire_snapshot_ids(base_main)
            .expire_older_than_ms(0)
            .apply(tx)
            .unwrap();

        let commit = tx.prepare_commit().await.unwrap();

        assert_eq!(commit.requirements(), [
            TableRequirement::UuidMatch {
                uuid: table.metadata().uuid()
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: MAIN_BRANCH.to_string(),
                snapshot_id: base_main
            },
        ]);
        assert_ne!(base_main, Some(older));
    }

    #[test]
    fn test_merge_requirements_keeps_the_first_requirement_on_each_value() {
        let main = |snapshot_id| TableRequirement::RefSnapshotIdMatch {
            r#ref: "main".to_string(),
            snapshot_id,
        };
        let branch = TableRequirement::RefSnapshotIdMatch {
            r#ref: "branch".to_string(),
            snapshot_id: Some(2),
        };
        let mut requirements = vec![main(None), TableRequirement::CurrentSchemaIdMatch {
            current_schema_id: 0,
        }];

        Transaction::merge_requirements(&mut requirements, vec![
            main(Some(1)),
            branch.clone(),
            TableRequirement::CurrentSchemaIdMatch {
                current_schema_id: 1,
            },
            TableRequirement::DefaultSpecIdMatch { default_spec_id: 0 },
            TableRequirement::LastAssignedFieldIdMatch {
                last_assigned_field_id: 3,
            },
            TableRequirement::LastAssignedFieldIdMatch {
                last_assigned_field_id: 4,
            },
        ]);

        assert_eq!(requirements, vec![
            main(None),
            TableRequirement::CurrentSchemaIdMatch {
                current_schema_id: 0
            },
            branch,
            TableRequirement::DefaultSpecIdMatch { default_spec_id: 0 },
            TableRequirement::LastAssignedFieldIdMatch {
                last_assigned_field_id: 3
            },
        ]);
    }

    #[tokio::test]
    async fn test_prepare_commit_with_fixed_commit_uuid_fails_and_writes_nothing() {
        let table = make_v2_minimal_table();
        let commit_uuid = uuid::Uuid::now_v7();
        let manifest = format!(
            "{}/{commit_uuid}-m0.avro",
            table.metadata().metadata_location().unwrap()
        );
        let file = DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path("test/fixed.parquet".to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(1)
            .partition_spec_id(table.metadata().default_partition_spec_id())
            .partition(Struct::from_iter([Some(Literal::long(300))]))
            .build()
            .unwrap();
        let tx = Transaction::new(&table);
        let tx = tx
            .fast_append()
            .set_commit_uuid(commit_uuid)
            .add_data_files(vec![file])
            .apply(tx)
            .unwrap();

        let err = tx.clone().prepare_commit().await.unwrap_err();

        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert!(!table.file_io().exists(&manifest).await.unwrap());
        // The same actions built without the check do write that manifest.
        tx.build_commit().await.unwrap();
        assert!(table.file_io().exists(&manifest).await.unwrap());
    }

    #[tokio::test]
    async fn test_prepare_commit_asserts_table_uuid_when_actions_require_nothing() {
        let table = make_v2_minimal_table();

        let commit = create_test_transaction(&table)
            .prepare_commit()
            .await
            .unwrap();

        assert_eq!(commit.requirements(), [TableRequirement::UuidMatch {
            uuid: table.metadata().uuid()
        }]);
    }

    #[tokio::test]
    async fn test_prepare_commit_without_actions_fails() {
        let err = Transaction::new(&make_v2_minimal_table())
            .prepare_commit()
            .await
            .unwrap_err();

        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
    }

    fn staged(table: &Table) -> Table {
        Table::builder()
            .metadata(table.metadata_ref())
            .identifier(table.identifier().clone())
            .file_io(table.file_io().clone())
            .runtime(test_runtime())
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn test_prepare_create_commit_rebuilds_the_staged_table_and_asserts_create() {
        let loaded = make_v2_minimal_table();
        let metadata = loaded.metadata();
        let commit = append_transaction(&staged(&loaded), "test/first.parquet")
            .prepare_create_commit()
            .await
            .unwrap();

        assert_eq!(commit.requirements(), [TableRequirement::NotExist]);
        let updates = commit.updates();
        assert_eq!(
            serde_json::to_value(updates)
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|u| u["action"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "assign-uuid",
                "upgrade-format-version",
                "add-schema",
                "set-current-schema",
                "add-spec",
                "set-default-spec",
                "add-sort-order",
                "set-default-sort-order",
                "set-location",
                "add-snapshot",
                "set-snapshot-ref",
            ]
        );
        assert_eq!(updates[0], TableUpdate::AssignUuid {
            uuid: metadata.uuid()
        });
        assert_eq!(updates[4], TableUpdate::AddSpec {
            spec: metadata
                .default_partition_spec()
                .as_ref()
                .clone()
                .into_unbound()
        });
        assert_eq!(updates[6], TableUpdate::AddSortOrder {
            sort_order: metadata.default_sort_order().as_ref().clone()
        });
        assert_eq!(updates[8], TableUpdate::SetLocation {
            location: metadata.location().to_string()
        });
    }

    #[tokio::test]
    async fn test_prepare_create_commit_refuses_a_table_with_a_metadata_location() {
        let loaded = make_v2_minimal_table();

        let err = append_transaction(&loaded, "test/first.parquet")
            .prepare_create_commit()
            .await
            .unwrap_err();

        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert_eq!(
            err.message(),
            "Cannot prepare a create commit for a table that has a metadata location"
        );
        let err = Transaction::new(&staged(&loaded))
            .prepare_create_commit()
            .await
            .unwrap_err();
        assert_eq!(err.message(), "Cannot prepare a commit without actions");
    }

    #[tokio::test]
    async fn test_prepare_commit_on_readonly_table_fails() {
        let table = make_v2_minimal_table();
        let readonly = Table::builder()
            .metadata(table.metadata_ref())
            .identifier(table.identifier().clone())
            .file_io(table.file_io().clone())
            .runtime(test_runtime())
            .readonly(true)
            .build()
            .unwrap();

        let err = create_test_transaction(&readonly)
            .prepare_commit()
            .await
            .unwrap_err();

        assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
        assert_eq!(err.message(), "Cannot modify a read-only table");
    }

    #[tokio::test]
    async fn test_transaction_snapshot_summary() {
        let catalog = new_memory_catalog().await;
        let table = make_v3_minimal_table_in_catalog(&catalog).await;

        let mut file_seq = 0u32;
        let mut append_file = |table: &Table, record_count: u64, file_size: u64| {
            file_seq += 1;
            let file = DataFileBuilder::default()
                .content(DataContentType::Data)
                .file_path(format!("test/{file_seq}.parquet"))
                .file_format(DataFileFormat::Parquet)
                .file_size_in_bytes(file_size)
                .record_count(record_count)
                .partition(Struct::from_iter([Some(Literal::long(1))]))
                .partition_spec_id(0)
                .build()
                .unwrap();
            let tx = Transaction::new(table);
            tx.fast_append()
                .add_data_files(vec![file])
                .apply(tx)
                .unwrap()
        };

        let table = append_file(&table, /*record_count=*/ 10, /*file_size=*/ 100)
            .commit(&catalog)
            .await
            .unwrap();
        let table = append_file(&table, /*record_count=*/ 20, /*file_size=*/ 200)
            .commit(&catalog)
            .await
            .unwrap();

        let summary = &table
            .metadata()
            .current_snapshot()
            .unwrap()
            .summary()
            .additional_properties;

        assert_eq!(summary.get("total-records").unwrap(), "30");
        assert_eq!(summary.get("total-data-files").unwrap(), "2");
        assert_eq!(summary.get("total-files-size").unwrap(), "300");
    }

    #[tokio::test]
    async fn test_commit_to_encrypted_table() {
        let table = make_encrypted_table().await.with_metadata_location(
            "memory:///table/metadata/00000-9c12d441-03fe-4693-9a96-a0705ddf69c1.metadata.json"
                .to_string(),
        );
        let refreshed_table = table.clone();
        let update_table = table.clone();
        let mut mock_catalog = MockCatalog::new();
        mock_catalog
            .expect_load_table()
            .times(1)
            .returning_st(move |_| {
                let refreshed_table = refreshed_table.clone();
                Box::pin(async move { Ok(refreshed_table) })
            });
        mock_catalog
            .expect_update_table()
            .times(1)
            .returning_st(move |commit| {
                let update_table = update_table.clone();
                Box::pin(async move { commit.apply(update_table) })
            });

        let tx = Transaction::new(&table);
        let tx = tx
            .update_table_properties()
            .set("test.key".to_string(), "test.value".to_string())
            .apply(tx)
            .unwrap();

        let updated_table = tx.commit(&mock_catalog).await.unwrap();

        assert_eq!(
            updated_table
                .metadata()
                .properties()
                .get(TableProperties::PROPERTY_ENCRYPTION_KEY_ID)
                .map(String::as_str),
            Some("master-1")
        );
        assert_eq!(
            updated_table
                .metadata()
                .properties()
                .get("test.key")
                .map(String::as_str),
            Some("test.value")
        );
        assert!(updated_table.encryption_manager().is_some());
    }
}

#[cfg(test)]
mod test_row_lineage {
    use crate::memory::tests::new_memory_catalog;
    use crate::spec::{
        DataContentType, DataFile, DataFileBuilder, DataFileFormat, Literal, Struct,
    };
    use crate::transaction::tests::make_v3_minimal_table_in_catalog;
    use crate::transaction::{ApplyTransactionAction, Transaction};

    #[tokio::test]
    async fn test_fast_append_with_row_lineage() {
        // Helper function to create a data file with specified number of rows
        fn file_with_rows(record_count: u64) -> DataFile {
            DataFileBuilder::default()
                .content(DataContentType::Data)
                .file_path(format!("test/{record_count}.parquet"))
                .file_format(DataFileFormat::Parquet)
                .file_size_in_bytes(100)
                .record_count(record_count)
                .partition(Struct::from_iter([Some(Literal::long(0))]))
                .partition_spec_id(0)
                .build()
                .unwrap()
        }
        let catalog = new_memory_catalog().await;

        let table = make_v3_minimal_table_in_catalog(&catalog).await;

        // Check initial state - next_row_id should be 0
        assert_eq!(table.metadata().next_row_id(), 0);

        // First fast append with 30 rows
        let tx = Transaction::new(&table);
        let data_file_30 = file_with_rows(30);
        let action = tx.fast_append().add_data_files(vec![data_file_30]);
        let tx = action.apply(tx).unwrap();
        let table = tx.commit(&catalog).await.unwrap();

        // Check snapshot and table state after first append
        let snapshot = table.metadata().current_snapshot().unwrap();
        assert_eq!(snapshot.first_row_id(), Some(0));
        assert_eq!(table.metadata().next_row_id(), 30);

        // Check written manifest for first_row_id
        let snapshot = table.metadata().current_snapshot().unwrap();
        let manifest_list = table.manifest_list_reader(snapshot).load().await.unwrap();

        assert_eq!(manifest_list.entries().len(), 1);
        let manifest_file = &manifest_list.entries()[0];
        assert_eq!(manifest_file.first_row_id, Some(0));

        // Second fast append with 17 and 11 rows
        let tx = Transaction::new(&table);
        let data_file_17 = file_with_rows(17);
        let data_file_11 = file_with_rows(11);
        let action = tx
            .fast_append()
            .add_data_files(vec![data_file_17, data_file_11]);
        let tx = action.apply(tx).unwrap();
        let table = tx.commit(&catalog).await.unwrap();

        // Check snapshot and table state after second append
        let snapshot = table.metadata().current_snapshot().unwrap();
        assert_eq!(snapshot.first_row_id(), Some(30));
        assert_eq!(table.metadata().next_row_id(), 30 + 17 + 11);

        // Check written manifest for first_row_id
        let manifest_list = table.manifest_list_reader(snapshot).load().await.unwrap();
        assert_eq!(manifest_list.entries().len(), 2);
        let manifest_file = &manifest_list.entries()[1];
        assert_eq!(manifest_file.first_row_id, Some(30));
    }
}
