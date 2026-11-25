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
use uuid::Uuid;

use crate::error::Result;
use crate::spec::{DataFile, ManifestEntry, ManifestFile, Operation};
use crate::table::Table;
use crate::transaction::row_level::{RowLevelRequest, base_manifests, dedupe, plan};
use crate::transaction::snapshot::{
    DefaultManifestProcess, SnapshotProduceOperation, SnapshotProducer,
};
use crate::transaction::{ActionCommit, TransactionAction};

/// Deletes live data files and adds new ones in one snapshot.
///
/// Files to delete are matched by path against the base snapshot; a file that is not live
/// there fails the action. Delete files that can no longer apply to a live data file are
/// removed as well. The operation is `append` when it only adds, `delete` when it only
/// deletes, and `overwrite` otherwise. A schema update for the new files goes before this
/// action in the transaction: the snapshot records the schema current when it is built.
/// Supported for format version 2.
pub struct OverwriteAction {
    check_duplicate: bool,
    delete_all: bool,
    snapshot_properties: HashMap<String, String>,
    added_data_files: Vec<DataFile>,
    deleted_data_files: Vec<DataFile>,
}

impl OverwriteAction {
    pub(crate) fn new() -> Self {
        Self {
            check_duplicate: true,
            delete_all: false,
            snapshot_properties: HashMap::default(),
            added_data_files: vec![],
            deleted_data_files: vec![],
        }
    }

    /// Set whether to refuse added files that the table already references.
    pub fn with_check_duplicate(mut self, v: bool) -> Self {
        self.check_duplicate = v;
        self
    }

    /// Add data files to the snapshot.
    pub fn add_data_files(mut self, data_files: impl IntoIterator<Item = DataFile>) -> Self {
        self.added_data_files.extend(data_files);
        self
    }

    /// Mark live data files of the base snapshot as deleted.
    pub fn delete_data_files(mut self, data_files: impl IntoIterator<Item = DataFile>) -> Self {
        self.deleted_data_files.extend(data_files);
        self
    }

    /// Mark every live data file of the base snapshot as deleted, without listing them.
    pub fn delete_all_data_files(mut self) -> Self {
        self.delete_all = true;
        self
    }

    /// Set snapshot summary properties.
    pub fn set_snapshot_properties(mut self, snapshot_properties: HashMap<String, String>) -> Self {
        self.snapshot_properties = snapshot_properties;
        self
    }
}

#[async_trait]
impl TransactionAction for OverwriteAction {
    fn has_fixed_commit_uuid(&self) -> bool {
        false
    }

    fn refuses_rebase(&self) -> bool {
        true
    }

    async fn commit(self: Arc<Self>, table: &Table) -> Result<ActionCommit> {
        let added_data_files = dedupe(&self.added_data_files);
        let operation = OverwriteOperation {
            adds: !added_data_files.is_empty(),
            deletes: self.delete_all || !self.deleted_data_files.is_empty(),
        };
        let changes = plan(table, RowLevelRequest {
            added_data_files: &added_data_files,
            added_delete_files: &[],
            deleted_data_files: &self.deleted_data_files,
            delete_all: self.delete_all,
            check_duplicate: self.check_duplicate,
            prune_deletes: true,
        })?;
        let snapshot_producer = SnapshotProducer::new(
            table,
            Uuid::now_v7(),
            self.snapshot_properties.clone(),
            changes.added_data_files().to_vec(),
        )
        .with_row_level(changes);
        snapshot_producer
            .commit(operation, DefaultManifestProcess)
            .await
    }
}

struct OverwriteOperation {
    adds: bool,
    deletes: bool,
}

impl SnapshotProduceOperation for OverwriteOperation {
    fn operation(&self) -> Operation {
        match (self.adds, self.deletes) {
            (true, false) => Operation::Append,
            (false, true) => Operation::Delete,
            _ => Operation::Overwrite,
        }
    }

    async fn delete_entries(
        &self,
        _snapshot_produce: &SnapshotProducer<'_>,
    ) -> Result<Vec<ManifestEntry>> {
        Ok(vec![])
    }

    async fn existing_manifest(
        &self,
        snapshot_produce: &SnapshotProducer<'_>,
    ) -> Result<Vec<ManifestFile>> {
        base_manifests(snapshot_produce.table).await
    }
}
