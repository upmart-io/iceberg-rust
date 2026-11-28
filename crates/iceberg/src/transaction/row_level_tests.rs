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

//! Tests of the overwrite and row delta actions on a format version 2 table.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use futures::TryStreamExt;
use parquet::file::properties::WriterProperties;
use uuid::Uuid;

use crate::arrow::{RecordBatchPartitionSplitter, arrow_schema_to_schema, schema_to_arrow_schema};
use crate::expr::{Predicate, Reference};
use crate::memory::tests::new_memory_catalog;
use crate::spec::{
    DataContentType, DataFile, DataFileBuilder, DataFileFormat, Datum, FormatVersion, ListType,
    Literal, MAIN_BRANCH, ManifestContentType, ManifestEntry, ManifestFile, ManifestListWriter,
    ManifestStatus, ManifestWriterBuilder, NestedField, NestedFieldRef, Operation, PartitionKey,
    PartitionSpec, PrimitiveLiteral, PrimitiveType, Schema, SchemaRef, Snapshot, SnapshotReference,
    SnapshotRetention, Struct, StructType, Summary, Transform, Type, UnboundPartitionSpec,
};
use crate::table::Table;
use crate::transaction::{AddColumn, ApplyTransactionAction, Transaction};
use crate::transform::create_transform_function;
use crate::writer::base_writer::data_file_writer::DataFileWriterBuilder;
use crate::writer::base_writer::equality_delete_writer::{
    EqualityDeleteFileWriterBuilder, EqualityDeleteWriterConfig,
};
use crate::writer::file_writer::ParquetWriterBuilder;
use crate::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator,
};
use crate::writer::file_writer::rolling_writer::RollingFileWriterBuilder;
use crate::writer::partitioning::PartitioningWriter;
use crate::writer::partitioning::clustered_writer::ClusteredWriter;
use crate::writer::partitioning::fanout_writer::FanoutWriter;
use crate::writer::{IcebergWriter, IcebergWriterBuilder};
use crate::{Catalog, ErrorKind, NamespaceIdent, TableCommit, TableCreation, TableUpdate};

/// A format version 2 table `(id long, note string)` in a fresh memory catalog.
async fn new_table() -> (impl Catalog, Table) {
    let catalog = new_memory_catalog().await;
    let namespace = NamespaceIdent::new(format!("ns-{}", Uuid::new_v4()));
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "note", Type::Primitive(PrimitiveType::String)).into(),
        ])
        .build()
        .unwrap();
    let creation = TableCreation::builder()
        .name("t".to_string())
        .schema(schema)
        .format_version(FormatVersion::V2)
        .build();
    let table = catalog.create_table(&namespace, creation).await.unwrap();
    (catalog, table)
}

fn batch(schema: &Schema, rows: &[(i64, &str)]) -> RecordBatch {
    let arrow = Arc::new(schema_to_arrow_schema(schema).unwrap());
    let columns = arrow
        .fields()
        .iter()
        .map(|f| -> ArrayRef {
            match f.name().as_str() {
                "id" => Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))),
                "note" => Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.1))),
                _ => Arc::new(Int64Array::from_iter_values(rows.iter().map(|_| 0))),
            }
        })
        .collect();
    RecordBatch::try_new(arrow, columns).unwrap()
}

fn rolling(
    table: &Table,
    schema: SchemaRef,
    prefix: &str,
) -> RollingFileWriterBuilder<
    ParquetWriterBuilder,
    DefaultLocationGenerator,
    DefaultFileNameGenerator,
> {
    RollingFileWriterBuilder::new_with_default_file_size(
        ParquetWriterBuilder::new(WriterProperties::builder().build(), schema),
        table.file_io().clone(),
        DefaultLocationGenerator::new(table.metadata()).unwrap(),
        // A fresh prefix per file: the generator numbers files from zero each time.
        DefaultFileNameGenerator::new(
            format!("{prefix}-{}", Uuid::new_v4()),
            None,
            DataFileFormat::Parquet,
        ),
    )
}

/// Writes `rows` under `schema` as one data file.
async fn data_file(table: &Table, schema: SchemaRef, rows: &[(i64, &str)]) -> DataFile {
    let mut writer = DataFileWriterBuilder::new(rolling(table, schema.clone(), "data"))
        .build(None)
        .await
        .unwrap();
    writer.write(batch(&schema, rows)).await.unwrap();
    writer.close().await.unwrap().remove(0)
}

/// Writes an equality delete file on `id` for `keys`.
async fn key_deletes(table: &Table, keys: &[i64]) -> DataFile {
    let schema = table.metadata().current_schema().clone();
    let config = EqualityDeleteWriterConfig::new(vec![1], schema.clone()).unwrap();
    let delete_schema =
        Arc::new(arrow_schema_to_schema(config.projected_arrow_schema_ref()).unwrap());
    let mut writer =
        EqualityDeleteFileWriterBuilder::new(rolling(table, delete_schema, "eqdel"), config)
            .build(None)
            .await
            .unwrap();
    let rows: Vec<(i64, &str)> = keys.iter().map(|k| (*k, "")).collect();
    writer.write(batch(&schema, &rows)).await.unwrap();
    writer.close().await.unwrap().remove(0)
}

/// Every row a reader of the head sees, as `(id, note)`, sorted.
async fn read(table: &Table) -> Vec<(i64, String)> {
    read_at(table, None).await
}

async fn read_at(table: &Table, snapshot_id: Option<i64>) -> Vec<(i64, String)> {
    let scan = table.scan().select(["id", "note"]);
    let scan = match snapshot_id {
        Some(id) => scan.snapshot_id(id),
        None => scan,
    };
    let batches: Vec<RecordBatch> = scan
        .build()
        .unwrap()
        .to_arrow()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut rows = vec![];
    for b in batches {
        let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        let notes = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        for i in 0..b.num_rows() {
            rows.push((ids.value(i), notes.value(i).to_string()));
        }
    }
    rows.sort();
    rows
}

fn rows(list: &[(i64, &str)]) -> Vec<(i64, String)> {
    list.iter().map(|(i, n)| (*i, n.to_string())).collect()
}

async fn append(catalog: &impl Catalog, table: &Table, files: Vec<DataFile>) -> Table {
    let tx = Transaction::new(table);
    tx.fast_append()
        .add_data_files(files)
        .apply(tx)
        .unwrap()
        .commit(catalog)
        .await
        .unwrap()
}

/// Paths of the live files of the head with their content and data sequence number.
async fn live_files(table: &Table) -> Vec<(String, DataContentType, i64)> {
    let snapshot = table.metadata().current_snapshot().unwrap();
    let list = table.manifest_list_reader(snapshot).load().await.unwrap();
    let mut out = vec![];
    for m in list.entries() {
        let manifest = table.manifest_reader().read(m).await.unwrap();
        for e in manifest.entries().iter().filter(|e| e.is_alive()) {
            out.push((
                e.file_path().to_string(),
                e.content_type(),
                e.sequence_number().unwrap(),
            ));
        }
    }
    out.sort_by(|x, y| x.0.cmp(&y.0));
    out
}

#[tokio::test]
async fn test_overwrite_leaves_only_new_files_live() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    let b = data_file(&table, schema.clone(), &[(2, "b")]).await;
    let table = append(&catalog, &table, vec![b.clone()]).await;
    let c = data_file(&table, schema.clone(), &[(3, "c")]).await;
    let base_seq = table.metadata().last_sequence_number();

    let tx = Transaction::new(&table);
    let table = tx
        .overwrite()
        .delete_data_files([a.clone(), b.clone()])
        .add_data_files([c.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    assert_eq!(read(&table).await, rows(&[(3, "c")]));
    let head = table.metadata().current_snapshot().unwrap();
    assert_eq!(head.sequence_number(), base_seq + 1);
    assert_eq!(live_files(&table).await, vec![(
        c.file_path().to_string(),
        DataContentType::Data,
        base_seq + 1
    )]);
    let summary = head.summary();
    assert_eq!(summary.operation, Operation::Overwrite);
    let props = &summary.additional_properties;
    assert_eq!(props["deleted-data-files"], "2");
    assert_eq!(props["added-data-files"], "1");
    assert_eq!(props["total-data-files"], "1");
    assert_eq!(props["total-records"], "1");

    // The deleted entries keep their data sequence numbers and name this snapshot.
    let list = table.manifest_list_reader(head).load().await.unwrap();
    let mut deleted = vec![];
    for m in list.entries() {
        assert_eq!(m.content, ManifestContentType::Data);
        let manifest = table.manifest_reader().read(m).await.unwrap();
        for e in manifest.entries() {
            if e.status() == ManifestStatus::Deleted {
                assert_eq!(e.snapshot_id(), Some(head.snapshot_id()));
                deleted.push((e.file_path().to_string(), e.sequence_number().unwrap()));
            }
        }
    }
    deleted.sort();
    let mut expected = vec![
        (a.file_path().to_string(), base_seq - 1),
        (b.file_path().to_string(), base_seq),
    ];
    expected.sort();
    assert_eq!(deleted, expected);
}

#[tokio::test]
async fn test_overwrite_of_a_file_not_live_fails() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a]).await;
    let never_added = data_file(&table, schema, &[(2, "b")]).await;

    let tx = Transaction::new(&table);
    let err = tx
        .overwrite()
        .delete_data_files([never_added])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap_err();

    assert_eq!(err.kind(), ErrorKind::DataInvalid);
}

#[tokio::test]
async fn test_overwrite_with_schema_change_in_one_commit() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema, &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    let snapshots_before = table.metadata().snapshots().count();
    let new_schema = Arc::new(
        Schema::builder()
            .with_schema_id(1)
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                NestedField::optional(2, "note", Type::Primitive(PrimitiveType::String)).into(),
                NestedField::optional(3, "orders", Type::Primitive(PrimitiveType::Long)).into(),
            ])
            .build()
            .unwrap(),
    );
    let c = data_file(&table, new_schema.clone(), &[(1, "b")]).await;

    let tx = Transaction::new(&table);
    let tx = tx
        .update_schema()
        .add_column(AddColumn::optional(
            "orders",
            Type::Primitive(PrimitiveType::Long),
        ))
        .apply(tx)
        .unwrap();
    let table = tx
        .overwrite()
        .delete_data_files([a])
        .add_data_files([c])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    assert_eq!(table.metadata().snapshots().count(), snapshots_before + 1);
    let current = table.metadata().current_schema();
    assert_eq!(current.as_struct(), new_schema.as_struct());
    let head = table.metadata().current_snapshot().unwrap();
    assert_eq!(head.schema_id(), Some(current.schema_id()));
    assert_eq!(read(&table).await, rows(&[(1, "b")]));
}

#[tokio::test]
async fn test_prepared_overwrite_on_a_stale_base_is_refused() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    let c = data_file(&table, schema.clone(), &[(1, "c")]).await;
    let tx = Transaction::new(&table);
    let prepared = tx
        .overwrite()
        .delete_data_files([a])
        .add_data_files([c])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await
        .unwrap();
    let b = data_file(&table, schema, &[(2, "b")]).await;
    let landed = append(&catalog, &table, vec![b]).await;

    let err = catalog.update_table(prepared).await.unwrap_err();

    assert_eq!(err.kind(), ErrorKind::CatalogCommitConflicts);
    let head = catalog.load_table(table.identifier()).await.unwrap();
    assert_eq!(
        head.metadata().current_snapshot_id(),
        landed.metadata().current_snapshot_id()
    );
    assert_eq!(read(&head).await, rows(&[(1, "a"), (2, "b")]));
}

#[tokio::test]
async fn test_row_delta_replaces_rows_of_one_key() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let base = data_file(&table, schema.clone(), &[(1, "10"), (2, "20")]).await;
    let table = append(&catalog, &table, vec![base.clone()]).await;
    let base_manifests: Vec<String> = table
        .manifest_list_reader(table.metadata().current_snapshot().unwrap())
        .load()
        .await
        .unwrap()
        .entries()
        .iter()
        .map(|m| m.manifest_path.clone())
        .collect();
    let deletes = key_deletes(&table, &[1]).await;
    let added = data_file(&table, schema, &[(1, "25")]).await;

    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([deletes.clone()])
        .add_data_files([added.clone()])
        .set_snapshot_properties(HashMap::from([("writer".to_string(), "w1".to_string())]))
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    assert_eq!(read(&table).await, rows(&[(1, "25"), (2, "20")]));
    let head = table.metadata().current_snapshot().unwrap();
    let seq = head.sequence_number();
    let mut expected = vec![
        (base.file_path().to_string(), DataContentType::Data, seq - 1),
        (
            deletes.file_path().to_string(),
            DataContentType::EqualityDeletes,
            seq,
        ),
        (added.file_path().to_string(), DataContentType::Data, seq),
    ];
    expected.sort_by(|x, y| x.0.cmp(&y.0));
    assert_eq!(live_files(&table).await, expected);

    let list = table.manifest_list_reader(head).load().await.unwrap();
    let kept: Vec<&str> = list
        .entries()
        .iter()
        .filter(|m| base_manifests.contains(&m.manifest_path))
        .map(|m| m.manifest_path.as_str())
        .collect();
    assert_eq!(kept.len(), base_manifests.len());
    let new: Vec<(ManifestContentType, i64)> = list
        .entries()
        .iter()
        .filter(|m| !base_manifests.contains(&m.manifest_path))
        .map(|m| (m.content, m.sequence_number))
        .collect();
    assert_eq!(new, vec![
        (ManifestContentType::Data, seq),
        (ManifestContentType::Deletes, seq)
    ]);

    let summary = head.summary();
    assert_eq!(summary.operation, Operation::Overwrite);
    let props = &summary.additional_properties;
    assert_eq!(props["added-delete-files"], "1");
    assert_eq!(props["added-equality-deletes"], "1");
    assert_eq!(props["total-delete-files"], "1");
    assert_eq!(props["added-data-files"], "1");
    assert_eq!(props["writer"], "w1");
}

#[tokio::test]
async fn test_row_delta_with_only_deletes_is_a_delete_snapshot() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let base = data_file(&table, schema, &[(1, "10"), (2, "20")]).await;
    let table = append(&catalog, &table, vec![base]).await;
    let deletes = key_deletes(&table, &[1, 2]).await;

    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([deletes])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    assert!(read(&table).await.is_empty());
    let head = table.metadata().current_snapshot().unwrap();
    assert_eq!(head.summary().operation, Operation::Delete);
}

#[tokio::test]
async fn test_row_delta_refuses_a_data_file_as_delete_file() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let data = data_file(&table, schema, &[(1, "10")]).await;

    let tx = Transaction::new(&table);
    let err = tx
        .row_delta()
        .add_delete_files([data])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap_err();

    assert_eq!(err.kind(), ErrorKind::DataInvalid);
}

#[tokio::test]
async fn test_prepared_row_delta_on_a_stale_base_is_refused() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let base = data_file(&table, schema.clone(), &[(1, "10")]).await;
    let table = append(&catalog, &table, vec![base]).await;
    let deletes = key_deletes(&table, &[1]).await;
    let tx = Transaction::new(&table);
    let prepared = tx
        .row_delta()
        .add_delete_files([deletes])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await
        .unwrap();
    let other = data_file(&table, schema, &[(2, "20")]).await;
    append(&catalog, &table, vec![other]).await;

    let err = catalog.update_table(prepared).await.unwrap_err();

    assert_eq!(err.kind(), ErrorKind::CatalogCommitConflicts);
    let head = catalog.load_table(table.identifier()).await.unwrap();
    assert_eq!(read(&head).await, rows(&[(1, "10"), (2, "20")]));
}

/// A table with data file A `(1, "10"), (2, "20")` and a row delta that deletes key 1 and adds
/// data file B `(1, "25")`; returns the table, A, B and the delete file.
async fn table_after_row_delta() -> (impl Catalog, Table, DataFile, DataFile, DataFile) {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "10"), (2, "20")]).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    let deletes = key_deletes(&table, &[1]).await;
    let b = data_file(&table, schema, &[(1, "25")]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([deletes.clone()])
        .add_data_files([b.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    (catalog, table, a, b, deletes)
}

async fn overwrite(
    catalog: &impl Catalog,
    table: &Table,
    delete: Vec<DataFile>,
    add: Vec<DataFile>,
) -> Table {
    let tx = Transaction::new(table);
    tx.overwrite()
        .delete_data_files(delete)
        .add_data_files(add)
        .apply(tx)
        .unwrap()
        .commit(catalog)
        .await
        .unwrap()
}

fn delete_files(live: &[(String, DataContentType, i64)]) -> Vec<&str> {
    live.iter()
        .filter(|(_, content, _)| *content != DataContentType::Data)
        .map(|(path, _, _)| path.as_str())
        .collect()
}

#[tokio::test]
async fn test_full_overwrite_after_row_delta_leaves_no_delete_files() {
    let (catalog, table, a, b, deletes) = table_after_row_delta().await;
    let removed_size =
        a.file_size_in_bytes() + b.file_size_in_bytes() + deletes.file_size_in_bytes();
    let schema = table.metadata().current_schema().clone();
    let c = data_file(&table, schema, &[(3, "30")]).await;

    let table = overwrite(&catalog, &table, vec![a, b], vec![c.clone()]).await;

    assert_eq!(read(&table).await, rows(&[(3, "30")]));
    let live = live_files(&table).await;
    assert!(delete_files(&live).is_empty());
    assert_eq!(live.len(), 1);
    let props = &table
        .metadata()
        .current_snapshot()
        .unwrap()
        .summary()
        .additional_properties;
    assert_eq!(props["removed-delete-files"], "1");
    assert_eq!(props["total-delete-files"], "0");
    assert_eq!(props["total-equality-deletes"], "0");
    assert_eq!(props["removed-equality-deletes"], "1");
    assert_eq!(props["deleted-records"], "3");
    assert_eq!(props["removed-files-size"], removed_size.to_string());
}

#[tokio::test]
async fn test_overwrite_keeps_a_delete_file_that_applies_to_a_kept_data_file() {
    let (catalog, table, _a, b, deletes) = table_after_row_delta().await;
    let schema = table.metadata().current_schema().clone();
    let c = data_file(&table, schema, &[(3, "30")]).await;

    // A, older than the delete file, stays live, so the delete of key 1 still applies to it.
    let table = overwrite(&catalog, &table, vec![b], vec![c]).await;

    assert_eq!(read(&table).await, rows(&[(2, "20"), (3, "30")]));
    assert_eq!(delete_files(&live_files(&table).await), vec![
        deletes.file_path()
    ]);
    let props = &table
        .metadata()
        .current_snapshot()
        .unwrap()
        .summary()
        .additional_properties;
    assert_eq!(props["total-data-files"], "2");
    assert_eq!(props["total-delete-files"], "1");
}

#[tokio::test]
async fn test_overwrite_drops_an_equality_delete_of_the_same_sequence_as_the_oldest_data() {
    let (catalog, table, a, _b, _) = table_after_row_delta().await;

    // B has the delete file's sequence number, which an equality delete does not apply to.
    let table = overwrite(&catalog, &table, vec![a], vec![]).await;

    assert_eq!(read(&table).await, rows(&[(1, "25")]));
    assert!(delete_files(&live_files(&table).await).is_empty());
}

// ---------------------------------------------------------------------------
// Partition spec evolution
// ---------------------------------------------------------------------------

/// A format version 2 table `(id long, note string)` partitioned by `identity(id)`.
async fn new_partitioned_table() -> (impl Catalog, Table) {
    let (catalog, table) = new_table().await;
    let table = set_default_spec(&catalog, &table, &[("id", Transform::Identity)]).await;
    (catalog, table)
}

/// Adds a spec over `id` with `fields` and makes it the default.
async fn set_default_spec(
    catalog: &impl Catalog,
    table: &Table,
    fields: &[(&str, Transform)],
) -> Table {
    let mut spec = UnboundPartitionSpec::builder();
    for (name, transform) in fields {
        spec = spec.add_partition_field(1, *name, *transform).unwrap();
    }
    let commit = TableCommit::builder()
        .ident(table.identifier().clone())
        .updates(vec![
            TableUpdate::AddSpec { spec: spec.build() },
            TableUpdate::SetDefaultSpec { spec_id: -1 },
        ])
        .requirements(vec![])
        .build();
    catalog.update_table(commit).await.unwrap()
}

/// The partition of key `id` under `spec`, whose fields all derive from `id`.
fn partition(spec: &PartitionSpec, id: i64) -> Struct {
    Struct::from_iter(spec.fields().iter().map(|f| {
        create_transform_function(&f.transform)
            .unwrap()
            .transform_literal(&Datum::long(id))
            .unwrap()
            .map(Literal::from)
    }))
}

fn key_in(table: &Table, spec_id: i32, id: i64) -> PartitionKey {
    let spec = table.metadata().partition_spec_by_id(spec_id).unwrap();
    PartitionKey::new(
        spec.as_ref().clone(),
        table.metadata().current_schema().clone(),
        partition(spec, id),
    )
}

/// Writes `rows`, all of key `id`, as one data file in partition `id` of spec `spec_id`.
async fn data_file_in(table: &Table, spec_id: i32, id: i64, rows: &[(i64, &str)]) -> DataFile {
    let schema = table.metadata().current_schema().clone();
    let mut writer = DataFileWriterBuilder::new(rolling(table, schema.clone(), "data"))
        .build(Some(key_in(table, spec_id, id)))
        .await
        .unwrap();
    writer.write(batch(&schema, rows)).await.unwrap();
    writer.close().await.unwrap().remove(0)
}

/// Writes an equality delete on `id` for key `id`, in partition `id` of spec `spec_id`.
async fn key_delete_in(table: &Table, spec_id: i32, id: i64) -> DataFile {
    let schema = table.metadata().current_schema().clone();
    let config = EqualityDeleteWriterConfig::new(vec![1], schema.clone()).unwrap();
    let delete_schema =
        Arc::new(arrow_schema_to_schema(config.projected_arrow_schema_ref()).unwrap());
    let mut writer =
        EqualityDeleteFileWriterBuilder::new(rolling(table, delete_schema, "eqdel"), config)
            .build(Some(key_in(table, spec_id, id)))
            .await
            .unwrap();
    writer.write(batch(&schema, &[(id, "")])).await.unwrap();
    writer.close().await.unwrap().remove(0)
}

/// Manifests of the head with their entries.
async fn head_manifests(table: &Table) -> Vec<(ManifestFile, Vec<ManifestEntry>)> {
    let snapshot = table.metadata().current_snapshot().unwrap();
    let list = table.manifest_list_reader(snapshot).load().await.unwrap();
    let mut out = vec![];
    for m in list.entries() {
        let manifest = table.manifest_reader().read(m).await.unwrap();
        out.push((
            m.clone(),
            manifest.entries().iter().map(|e| (**e).clone()).collect(),
        ));
    }
    out
}

async fn spec_evolution_case(new_spec: &[(&str, Transform)]) {
    let (catalog, table) = new_partitioned_table().await;
    let old_spec = table.metadata().default_partition_spec_id();
    let a1 = data_file_in(&table, old_spec, 1, &[(1, "10")]).await;
    let a2 = data_file_in(&table, old_spec, 2, &[(2, "20")]).await;
    let table = append(&catalog, &table, vec![a1.clone(), a2.clone()]).await;
    let first = table.metadata().current_snapshot().unwrap().clone();
    let table = set_default_spec(&catalog, &table, new_spec).await;
    let new_spec_id = table.metadata().default_partition_spec_id();
    assert_ne!(new_spec_id, old_spec);

    // An equality delete under the old spec, added after the spec changed.
    let delete = key_delete_in(&table, old_spec, 1).await;
    let b = data_file_in(&table, new_spec_id, 1, &[(1, "25")]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete.clone()])
        .add_data_files([b.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    let delete_seq = table
        .metadata()
        .current_snapshot()
        .unwrap()
        .sequence_number();

    // Partial overwrite of the old-spec manifest: a2 goes, a1 stays.
    let c = data_file_in(&table, new_spec_id, 3, &[(3, "30")]).await;
    let table = overwrite(&catalog, &table, vec![a2.clone()], vec![c.clone()]).await;
    let head = table.metadata().current_snapshot().unwrap();

    assert_eq!(read(&table).await, rows(&[(1, "25"), (3, "30")]));
    let manifests = head_manifests(&table).await;
    let (rewritten, entries) = manifests
        .iter()
        .find(|(m, _)| m.added_snapshot_id == head.snapshot_id() && m.has_deleted_files())
        .unwrap();
    assert_eq!(rewritten.partition_spec_id, old_spec);
    let kept = entries
        .iter()
        .find(|e| e.file_path() == a1.file_path())
        .unwrap();
    assert_eq!(kept.status(), ManifestStatus::Existing);
    assert_eq!(
        kept.data_file.partition(),
        &partition(table.metadata().partition_spec_by_id(old_spec).unwrap(), 1)
    );
    assert_eq!(kept.snapshot_id(), Some(first.snapshot_id()));
    assert_eq!(kept.sequence_number(), Some(first.sequence_number()));
    assert_eq!(kept.file_sequence_number, Some(first.sequence_number()));
    let gone = entries
        .iter()
        .find(|e| e.file_path() == a2.file_path())
        .unwrap();
    assert_eq!(gone.status(), ManifestStatus::Deleted);
    assert_eq!(gone.snapshot_id(), Some(head.snapshot_id()));
    assert_eq!(gone.sequence_number(), Some(first.sequence_number()));
    assert_eq!(gone.file_sequence_number, Some(first.sequence_number()));
    assert_eq!(delete_files(&live_files(&table).await), vec![
        delete.file_path()
    ]);
    assert_eq!(
        head.summary().additional_properties["total-data-files"],
        "3"
    );

    // A full overwrite removes the old-spec delete in a delete manifest of the old spec.
    let table = overwrite(&catalog, &table, vec![a1, b, c], vec![]).await;
    let head = table.metadata().current_snapshot().unwrap();
    assert!(read(&table).await.is_empty());
    assert!(delete_files(&live_files(&table).await).is_empty());
    let (deletes, entries) = head_manifests(&table)
        .await
        .into_iter()
        .find(|(m, _)| m.content == ManifestContentType::Deletes)
        .unwrap();
    assert_eq!(deletes.partition_spec_id, old_spec);
    assert_eq!(deletes.added_snapshot_id, head.snapshot_id());
    assert_eq!(entries[0].status(), ManifestStatus::Deleted);
    assert_eq!(entries[0].sequence_number(), Some(delete_seq));
    assert_eq!(entries[0].file_sequence_number, Some(delete_seq));
    assert_eq!(head.summary().operation, Operation::Delete);
}

#[tokio::test]
async fn test_overwrite_after_spec_change_of_the_same_arity() {
    spec_evolution_case(&[("id_bucket", Transform::Bucket(4))]).await;
}

#[tokio::test]
async fn test_overwrite_after_spec_change_of_another_arity() {
    spec_evolution_case(&[
        ("id_identity", Transform::Identity),
        ("id_bucket", Transform::Bucket(4)),
    ])
    .await;
}

// ---------------------------------------------------------------------------
// Manifests, operations and empty commits
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_repeated_full_overwrites_do_not_accumulate_manifests() {
    let (catalog, mut table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let mut live = vec![];
    for i in 0..4 {
        let next = data_file(&table, schema.clone(), &[(i, "x")]).await;
        table = overwrite(&catalog, &table, live, vec![next.clone()]).await;
        live = vec![next];
    }

    // The manifest this commit marks deleted, and the one it adds.
    assert_eq!(head_manifests(&table).await.len(), 2);
    assert_eq!(read(&table).await, rows(&[(3, "x")]));
}

fn operation_of(table: &Table) -> Operation {
    table
        .metadata()
        .current_snapshot()
        .unwrap()
        .summary()
        .operation
        .clone()
}

#[tokio::test]
async fn test_overwrite_operation_names() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "a")]).await;
    let table = overwrite(&catalog, &table, vec![], vec![a.clone()]).await;
    assert_eq!(operation_of(&table), Operation::Append);
    let b = data_file(&table, schema, &[(2, "b")]).await;
    let table = overwrite(&catalog, &table, vec![a], vec![b.clone()]).await;
    assert_eq!(operation_of(&table), Operation::Overwrite);
    let table = overwrite(&catalog, &table, vec![b], vec![]).await;
    assert_eq!(operation_of(&table), Operation::Delete);
    let table = overwrite(&catalog, &table, vec![], vec![]).await;
    assert_eq!(operation_of(&table), Operation::Overwrite);
}

#[tokio::test]
async fn test_row_delta_operation_names() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema, &[(1, "a")]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_data_files([a])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    assert_eq!(operation_of(&table), Operation::Append);
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .set_snapshot_properties(HashMap::from([("k".to_string(), "v".to_string())]))
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    assert_eq!(operation_of(&table), Operation::Overwrite);
}

#[tokio::test]
async fn test_empty_overwrite_of_an_empty_table_makes_a_snapshot() {
    let (catalog, table) = new_table().await;

    let table = overwrite(&catalog, &table, vec![], vec![]).await;

    assert_eq!(operation_of(&table), Operation::Overwrite);
    assert!(live_files(&table).await.is_empty());
    assert!(read(&table).await.is_empty());
}

#[tokio::test]
async fn test_empty_overwrite_with_a_schema_change() {
    let (catalog, table) = new_table().await;
    let tx = Transaction::new(&table);
    let tx = tx
        .update_schema()
        .add_column(AddColumn::optional(
            "orders",
            Type::Primitive(PrimitiveType::Long),
        ))
        .apply(tx)
        .unwrap();

    let table = tx
        .overwrite()
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    let head = table.metadata().current_snapshot().unwrap();
    assert_eq!(head.schema_id(), Some(table.metadata().current_schema_id()));
    assert!(
        table
            .metadata()
            .current_schema()
            .field_by_name("orders")
            .is_some()
    );
}

#[tokio::test]
async fn test_overwrite_removes_deletes_when_no_data_is_live() {
    let (catalog, table) = new_table().await;
    let deletes = key_deletes(&table, &[1]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([deletes])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    assert_eq!(delete_files(&live_files(&table).await).len(), 1);

    let table = overwrite(&catalog, &table, vec![], vec![]).await;

    assert!(delete_files(&live_files(&table).await).is_empty());
}

/// A position delete file at `path` with no content on disk; only its metadata is committed.
fn position_delete(path: &str) -> DataFile {
    DataFileBuilder::default()
        .content(DataContentType::PositionDeletes)
        .file_path(path.to_string())
        .file_format(DataFileFormat::Parquet)
        .file_size_in_bytes(10)
        .record_count(1)
        .partition(Struct::empty())
        .partition_spec_id(0)
        .build()
        .unwrap()
}

#[tokio::test]
async fn test_overwrite_keeps_a_position_delete_of_the_oldest_live_sequence() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    let b = data_file(&table, schema.clone(), &[(2, "b")]).await;
    let pos = position_delete("memory:///pos-1.parquet");
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([pos.clone()])
        .add_data_files([b.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    // B has the position delete's sequence number, which a position delete applies to.
    let table = overwrite(&catalog, &table, vec![a], vec![]).await;
    assert_eq!(delete_files(&live_files(&table).await), vec![
        pos.file_path()
    ]);

    // A newer data file only: the position delete can no longer apply.
    let c = data_file(&table, schema, &[(3, "c")]).await;
    let table = overwrite(&catalog, &table, vec![b], vec![c]).await;
    assert!(delete_files(&live_files(&table).await).is_empty());
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

async fn row_delta_error(
    table: &Table,
    catalog: &impl Catalog,
    deletes: Vec<DataFile>,
) -> ErrorKind {
    let tx = Transaction::new(table);
    tx.row_delta()
        .add_delete_files(deletes)
        .apply(tx)
        .unwrap()
        .commit(catalog)
        .await
        .unwrap_err()
        .kind()
}

fn equality_delete(path: &str, ids: Vec<i32>) -> DataFile {
    DataFileBuilder::default()
        .content(DataContentType::EqualityDeletes)
        .file_path(path.to_string())
        .file_format(DataFileFormat::Parquet)
        .file_size_in_bytes(10)
        .record_count(1)
        .partition(Struct::empty())
        .partition_spec_id(0)
        .equality_ids(Some(ids))
        .build()
        .unwrap()
}

#[tokio::test]
async fn test_row_delta_validates_delete_files() {
    let (catalog, table) = new_table().await;

    assert_eq!(
        row_delta_error(&table, &catalog, vec![equality_delete(
            "memory:///e1",
            vec![]
        )])
        .await,
        ErrorKind::DataInvalid
    );
    assert_eq!(
        row_delta_error(&table, &catalog, vec![equality_delete(
            "memory:///e2",
            vec![99]
        )])
        .await,
        ErrorKind::DataInvalid
    );
    let mut dv = position_delete("memory:///dv.puffin");
    dv.file_format = DataFileFormat::Puffin;
    assert_eq!(
        row_delta_error(&table, &catalog, vec![dv]).await,
        ErrorKind::FeatureUnsupported
    );
    let mut wrong_spec = position_delete("memory:///p.parquet");
    wrong_spec.partition_spec_id = 7;
    assert_eq!(
        row_delta_error(&table, &catalog, vec![wrong_spec]).await,
        ErrorKind::DataInvalid
    );
}

#[tokio::test]
async fn test_row_delta_adds_a_repeated_delete_file_once_and_refuses_a_live_one() {
    let (catalog, table) = new_table().await;
    let deletes = key_deletes(&table, &[1]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([deletes.clone(), deletes.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    assert_eq!(delete_files(&live_files(&table).await).len(), 1);

    assert_eq!(
        row_delta_error(&table, &catalog, vec![deletes]).await,
        ErrorKind::DataInvalid
    );
}

#[tokio::test]
async fn test_overwrite_names_a_delete_file_passed_as_data() {
    let (catalog, table, _a, _b, deletes) = table_after_row_delta().await;
    let mut as_data = deletes.clone();
    as_data.content = DataContentType::Data;
    let tx = Transaction::new(&table);

    let err = tx
        .overwrite()
        .delete_data_files([as_data])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap_err();

    assert_eq!(err.kind(), ErrorKind::DataInvalid);
    assert!(err.message().contains("these are delete files"), "{err}");
}

// ---------------------------------------------------------------------------
// The stock commit path
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_stock_commit_does_not_rebase_a_row_delta_or_an_overwrite() {
    for overwrite_action in [false, true] {
        let (catalog, table) = new_table().await;
        let schema = table.metadata().current_schema().clone();
        let a = data_file(&table, schema.clone(), &[(1, "10")]).await;
        let table = append(&catalog, &table, vec![a.clone()]).await;
        let tx = Transaction::new(&table);
        let tx = if overwrite_action {
            tx.overwrite().delete_data_files([a]).apply(tx).unwrap()
        } else {
            let deletes = key_deletes(&table, &[1]).await;
            tx.row_delta()
                .add_delete_files([deletes])
                .apply(tx)
                .unwrap()
        };
        let concurrent = data_file(&table, schema, &[(1, "concurrent")]).await;
        let landed = append(&catalog, &table, vec![concurrent]).await;

        let err = tx.commit(&catalog).await.unwrap_err();

        assert_eq!(err.kind(), ErrorKind::CatalogCommitConflicts);
        assert!(!err.retryable());
        let head = catalog.load_table(table.identifier()).await.unwrap();
        assert_eq!(
            head.metadata().current_snapshot_id(),
            landed.metadata().current_snapshot_id()
        );
        assert_eq!(read(&head).await, rows(&[(1, "10"), (1, "concurrent")]));
    }
}

#[tokio::test]
async fn test_stock_commit_still_rebases_a_fast_append() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let late = data_file(&table, schema.clone(), &[(1, "late")]).await;
    let tx = Transaction::new(&table);
    let tx = tx.fast_append().add_data_files([late]).apply(tx).unwrap();
    let other = data_file(&table, schema, &[(2, "other")]).await;
    append(&catalog, &table, vec![other]).await;

    let table = tx.commit(&catalog).await.unwrap();

    assert_eq!(read(&table).await, rows(&[(1, "late"), (2, "other")]));
}

// ---------------------------------------------------------------------------
// Dropped sources, equality ids, shared paths and sequence numbers
// ---------------------------------------------------------------------------

/// Adds a spec over `note`, appends one file `(1, "a")` under it, and makes spec 0 the default
/// again; returns the table, the spec id over `note` and the file.
async fn table_with_a_file_under_a_note_spec() -> (impl Catalog, Table, i32, DataFile) {
    let (catalog, table) = new_table().await;
    let commit = TableCommit::builder()
        .ident(table.identifier().clone())
        .updates(vec![
            TableUpdate::AddSpec {
                spec: UnboundPartitionSpec::builder()
                    .add_partition_field(2, "note", Transform::Identity)
                    .unwrap()
                    .build(),
            },
            TableUpdate::SetDefaultSpec { spec_id: -1 },
        ])
        .requirements(vec![])
        .build();
    let table = catalog.update_table(commit).await.unwrap();
    let note_spec = table.metadata().default_partition_spec_id();
    let schema = table.metadata().current_schema().clone();
    let key = PartitionKey::new(
        table.metadata().default_partition_spec().as_ref().clone(),
        schema.clone(),
        Struct::from_iter([Some(Literal::string("a"))]),
    );
    let mut writer = DataFileWriterBuilder::new(rolling(&table, schema.clone(), "data"))
        .build(Some(key))
        .await
        .unwrap();
    writer.write(batch(&schema, &[(1, "a")])).await.unwrap();
    let old = writer.close().await.unwrap().remove(0);
    let table = append(&catalog, &table, vec![old.clone()]).await;
    let table = catalog
        .update_table(
            TableCommit::builder()
                .ident(table.identifier().clone())
                .updates(vec![TableUpdate::SetDefaultSpec { spec_id: 0 }])
                .requirements(vec![])
                .build(),
        )
        .await
        .unwrap();
    assert_ne!(table.metadata().default_partition_spec_id(), note_spec);
    (catalog, table, note_spec, old)
}

fn id_only_schema() -> SchemaRef {
    Arc::new(
        Schema::builder()
            .with_schema_id(1)
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            ])
            .build()
            .unwrap(),
    )
}

#[tokio::test]
async fn test_overwrite_of_a_file_under_a_spec_whose_source_was_dropped() {
    let (catalog, table, _, old) = table_with_a_file_under_a_note_spec().await;
    let tx = Transaction::new(&table);
    let tx = tx.update_schema().delete_column("note").apply(tx).unwrap();
    let c = data_file(&table, id_only_schema(), &[(2, "")]).await;

    let table = tx
        .overwrite()
        .delete_data_files([old])
        .add_data_files([c.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    assert!(
        table
            .metadata()
            .current_schema()
            .field_by_name("note")
            .is_none()
    );
    let live = live_files(&table).await;
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].0, c.file_path());
}

#[tokio::test]
async fn test_delete_file_under_a_spec_whose_source_was_dropped() {
    let (catalog, table, note_spec, old) = table_with_a_file_under_a_note_spec().await;
    let tx = Transaction::new(&table);
    let table = tx
        .update_schema()
        .delete_column("note")
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    // An equality delete on `id`, partitioned like the old file under the spec over `note`.
    let mut delete = equality_delete("memory:///old-spec-delete.parquet", vec![1]);
    delete.partition_spec_id = note_spec;
    delete.partition = Struct::from_iter([Some(Literal::string("a"))]);
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    assert_eq!(delete_files(&live_files(&table).await), vec![
        delete.file_path()
    ]);

    // Removing the last data file removes the delete too, in a manifest under the old spec.
    let table = overwrite(&catalog, &table, vec![old], vec![]).await;

    assert!(live_files(&table).await.is_empty());
    let head = table.metadata().current_snapshot().unwrap();
    let (deletes, _) = head_manifests(&table)
        .await
        .into_iter()
        .find(|(m, _)| m.content == ManifestContentType::Deletes)
        .unwrap();
    assert_eq!(deletes.partition_spec_id, note_spec);
    assert_eq!(deletes.added_snapshot_id, head.snapshot_id());
}

/// A table `(id long, f double, tags list<long>, s struct<x long>)` in a fresh memory catalog.
async fn new_table_with_nested_fields() -> (impl Catalog, Table) {
    let catalog = new_memory_catalog().await;
    let namespace = NamespaceIdent::new(format!("ns-{}", Uuid::new_v4()));
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "f", Type::Primitive(PrimitiveType::Double)).into(),
            NestedField::optional(
                3,
                "tags",
                Type::List(ListType::new(
                    NestedField::list_element(4, Type::Primitive(PrimitiveType::Long), false)
                        .into(),
                )),
            )
            .into(),
            NestedField::optional(
                5,
                "s",
                Type::Struct(StructType::new(vec![
                    NestedField::optional(6, "x", Type::Primitive(PrimitiveType::Long)).into(),
                ])),
            )
            .into(),
        ])
        .build()
        .unwrap();
    let creation = TableCreation::builder()
        .name("t".to_string())
        .schema(schema)
        .format_version(FormatVersion::V2)
        .build();
    let table = catalog.create_table(&namespace, creation).await.unwrap();
    (catalog, table)
}

#[tokio::test]
async fn test_equality_ids_must_be_non_floating_primitives_outside_lists_and_maps() {
    let (catalog, table) = new_table_with_nested_fields().await;

    for (ids, accepted) in [
        (vec![2], false),
        (vec![4], false),
        (vec![3], false),
        (vec![6], true),
        (vec![1, 6], true),
    ] {
        let delete = equality_delete(&format!("memory:///eq-{ids:?}.parquet"), ids.clone());
        let tx = Transaction::new(&table);
        let result = tx
            .row_delta()
            .add_delete_files([delete])
            .apply(tx)
            .unwrap()
            .prepare_commit()
            .await;
        assert_eq!(result.is_ok(), accepted, "equality ids {ids:?}");
    }
    drop(catalog);
}

#[tokio::test]
async fn test_row_delta_refuses_mismatched_delete_formats_and_shared_paths() {
    let (catalog, table) = new_table().await;

    let mut puffin_equality = equality_delete("memory:///eq.puffin", vec![1]);
    puffin_equality.file_format = DataFileFormat::Puffin;
    assert_eq!(
        row_delta_error(&table, &catalog, vec![puffin_equality]).await,
        ErrorKind::DataInvalid
    );
    let mut position_with_ids = position_delete("memory:///pos-ids.parquet");
    position_with_ids.equality_ids = Some(vec![1]);
    assert_eq!(
        row_delta_error(&table, &catalog, vec![position_with_ids]).await,
        ErrorKind::DataInvalid
    );

    let schema = table.metadata().current_schema().clone();
    let data = data_file(&table, schema, &[(1, "a")]).await;
    let mut same_path = position_delete(data.file_path());
    same_path.file_path = data.file_path().to_string();
    let tx = Transaction::new(&table);
    let err = tx
        .row_delta()
        .add_data_files([data])
        .add_delete_files([same_path])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::DataInvalid);
}

#[tokio::test]
async fn test_row_delta_check_duplicate_can_be_turned_off() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema, &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;

    let tx = Transaction::new(&table);
    let refused = tx
        .row_delta()
        .add_data_files([a.clone()])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await;
    let tx = Transaction::new(&table);
    let allowed = tx
        .row_delta()
        .with_check_duplicate(false)
        .add_data_files([a])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await;

    assert_eq!(refused.unwrap_err().kind(), ErrorKind::DataInvalid);
    assert!(allowed.is_ok());
}

/// Commits a snapshot that adds `files` with data sequence number `data_seq`; their file
/// sequence number is the snapshot's.
async fn append_with_data_sequence(
    catalog: &impl Catalog,
    table: &Table,
    files: Vec<DataFile>,
    data_seq: i64,
) -> Table {
    let metadata = table.metadata();
    let snapshot_id = 4_242_424_242;
    let seq = metadata.next_sequence_number();
    let location = metadata.metadata_location().unwrap();
    let mut writer = ManifestWriterBuilder::new(
        table
            .file_io()
            .new_output(format!("{location}/manual-{snapshot_id}.avro"))
            .unwrap(),
        Some(snapshot_id),
        metadata.current_schema().clone(),
        metadata.default_partition_spec().as_ref().clone(),
    )
    .build_v2_data();
    for f in files {
        writer.add_file(f, data_seq).unwrap();
    }
    let manifest = writer.write_manifest_file().await.unwrap();
    let mut manifests = table
        .manifest_list_reader(metadata.current_snapshot().unwrap())
        .load()
        .await
        .unwrap()
        .entries()
        .to_vec();
    manifests.push(manifest);
    let list_path = format!("{location}/snap-{snapshot_id}-manual.avro");
    let out = table.file_io().new_output(&list_path).unwrap();
    let mut list = ManifestListWriter::v2(
        out.writer().await.unwrap(),
        snapshot_id,
        metadata.current_snapshot_id(),
        seq,
    );
    list.add_manifests(manifests.into_iter()).unwrap();
    list.close().await.unwrap();
    let snapshot = Snapshot::builder()
        .with_snapshot_id(snapshot_id)
        .with_parent_snapshot_id(metadata.current_snapshot_id())
        .with_sequence_number(seq)
        .with_timestamp_ms(chrono::Utc::now().timestamp_millis())
        .with_manifest_list(list_path)
        .with_schema_id(metadata.current_schema_id())
        .with_summary(Summary {
            operation: Operation::Append,
            additional_properties: HashMap::new(),
        })
        .build();
    let commit = TableCommit::builder()
        .ident(table.identifier().clone())
        .updates(vec![
            TableUpdate::AddSnapshot { snapshot },
            TableUpdate::SetSnapshotRef {
                ref_name: MAIN_BRANCH.to_string(),
                reference: SnapshotReference::new(
                    snapshot_id,
                    SnapshotRetention::branch(None, None, None),
                ),
            },
        ])
        .requirements(vec![])
        .build();
    catalog.update_table(commit).await.unwrap()
}

#[tokio::test]
async fn test_kept_entry_keeps_a_data_sequence_lower_than_its_file_sequence() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let x = data_file(&table, schema.clone(), &[(9, "x")]).await;
    let table = append(&catalog, &table, vec![x]).await;
    let deletes = key_deletes(&table, &[1]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([deletes])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    let delete_seq = table
        .metadata()
        .current_snapshot()
        .unwrap()
        .sequence_number();
    // F and G get data sequence 1, below the delete's; their file sequence is above it.
    let f = data_file(&table, schema.clone(), &[(1, "old"), (2, "keep")]).await;
    let g = data_file(&table, schema, &[(3, "g")]).await;
    let table = append_with_data_sequence(&catalog, &table, vec![f.clone(), g.clone()], 1).await;
    let file_seq = table
        .metadata()
        .current_snapshot()
        .unwrap()
        .sequence_number();
    assert!(1 < delete_seq && delete_seq < file_seq);
    assert_eq!(read(&table).await, rows(&[(2, "keep"), (3, "g"), (9, "x")]));

    let table = overwrite(&catalog, &table, vec![g.clone()], vec![]).await;

    // Were F's sequence numbers swapped, the delete would no longer apply to it.
    assert_eq!(read(&table).await, rows(&[(2, "keep"), (9, "x")]));
    let kept = head_manifests(&table)
        .await
        .into_iter()
        .flat_map(|(_, entries)| entries)
        .find(|e| e.file_path() == f.file_path())
        .unwrap();
    assert_eq!(kept.status(), ManifestStatus::Existing);
    assert_eq!(kept.sequence_number(), Some(1));
    assert_eq!(kept.file_sequence_number, Some(file_seq));
    let removed = head_manifests(&table)
        .await
        .into_iter()
        .flat_map(|(_, entries)| entries)
        .find(|e| e.file_path() == g.file_path())
        .unwrap();
    assert_eq!(removed.status(), ManifestStatus::Deleted);
    assert_eq!(removed.sequence_number(), Some(1));
    assert_eq!(removed.file_sequence_number, Some(file_seq));
}

// ---------------------------------------------------------------------------
// Data sequence numbers, type promotion, upgraded tables
// ---------------------------------------------------------------------------

/// Only a compacted file (data seq 1, file seq above the delete's) stays live; the delete must stay.
#[tokio::test]
async fn test_pruning_uses_the_data_sequence_of_a_compacted_file() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let x = data_file(&table, schema.clone(), &[(9, "x")]).await;
    let table = append(&catalog, &table, vec![x.clone()]).await;
    let deletes = key_deletes(&table, &[1]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([deletes])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    let f = data_file(&table, schema, &[(1, "old"), (2, "keep")]).await;
    let table = append_with_data_sequence(&catalog, &table, vec![f], 1).await;
    assert_eq!(read(&table).await, rows(&[(2, "keep"), (9, "x")]));

    let table = overwrite(&catalog, &table, vec![x], vec![]).await;

    assert_eq!(read(&table).await, rows(&[(2, "keep")]));
    assert_eq!(delete_files(&live_files(&table).await).len(), 1);
}

/// `(id long, part int)` partitioned by identity(part).
async fn int_partitioned_table() -> (impl Catalog, Table) {
    let catalog = new_memory_catalog().await;
    let namespace = NamespaceIdent::new(format!("ns-{}", Uuid::new_v4()));
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "part", Type::Primitive(PrimitiveType::Int)).into(),
        ])
        .build()
        .unwrap();
    let spec = UnboundPartitionSpec::builder()
        .add_partition_field(2, "part", Transform::Identity)
        .unwrap()
        .build();
    let creation = TableCreation::builder()
        .name("t".to_string())
        .schema(schema)
        .partition_spec(spec)
        .format_version(FormatVersion::V2)
        .build();
    let table = catalog.create_table(&namespace, creation).await.unwrap();
    (catalog, table)
}

async fn int_file(table: &Table, id: i64, part: i32) -> DataFile {
    let schema = table.metadata().current_schema().clone();
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let part_col: ArrayRef = match arrow.field(1).data_type() {
        arrow_schema::DataType::Int32 => Arc::new(arrow_array::Int32Array::from(vec![part])),
        _ => Arc::new(Int64Array::from(vec![part as i64])),
    };
    let batch = RecordBatch::try_new(arrow, vec![
        Arc::new(Int64Array::from(vec![id])) as ArrayRef,
        part_col,
    ])
    .unwrap();
    let spec = table.metadata().default_partition_spec().as_ref().clone();
    let value = match schema.field_by_id(2).unwrap().field_type.as_ref() {
        Type::Primitive(PrimitiveType::Int) => Literal::int(part),
        _ => Literal::long(part as i64),
    };
    let key = PartitionKey::new(spec, schema.clone(), Struct::from_iter([Some(value)]));
    let mut writer = DataFileWriterBuilder::new(rolling(table, schema, "data"))
        .build(Some(key))
        .await
        .unwrap();
    writer.write(batch).await.unwrap();
    writer.close().await.unwrap().remove(0)
}

/// The partition source `part` is promoted int -> long, then an old manifest is rewritten.
#[tokio::test]
async fn test_overwrite_after_promoting_the_partition_source() {
    let (catalog, table) = int_partitioned_table().await;
    let a = int_file(&table, 1, 1).await;
    let b = int_file(&table, 2, 2).await;
    let table = append(&catalog, &table, vec![a.clone(), b.clone()]).await;
    let promoted = Schema::builder()
        .with_schema_id(1)
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "part", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()
        .unwrap();
    let table = catalog
        .update_table(
            TableCommit::builder()
                .ident(table.identifier().clone())
                .updates(vec![
                    TableUpdate::AddSchema { schema: promoted },
                    TableUpdate::SetCurrentSchema { schema_id: -1 },
                ])
                .requirements(vec![])
                .build(),
        )
        .await
        .unwrap();
    let c = int_file(&table, 3, 3).await;

    let tx = Transaction::new(&table);
    let result = tx
        .overwrite()
        .delete_data_files([b])
        .add_data_files([c])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await;
    let table = match result {
        Ok(t) => t,
        Err(e) => panic!("overwrite after promotion failed: {e}"),
    };
    // The kept pre-promotion file is rewritten with its partition value as the promoted type.
    let kept = head_manifests(&table)
        .await
        .into_iter()
        .flat_map(|(_, entries)| entries)
        .find(|e| e.file_path() == a.file_path())
        .unwrap();
    assert_eq!(kept.status(), ManifestStatus::Existing);
    assert_eq!(
        kept.data_file.partition(),
        &Struct::from_iter([Some(Literal::long(1))])
    );
    let scanned: Vec<RecordBatch> = table
        .scan()
        .select(["id"])
        .build()
        .unwrap()
        .to_arrow()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let n: usize = scanned.iter().map(|b| b.num_rows()).sum();
    assert_eq!(n, 2);
}

/// Overwrite and row delta on a table upgraded from format version 1.
#[tokio::test]
async fn test_overwrite_and_row_delta_on_a_table_upgraded_from_v1() {
    let catalog = new_memory_catalog().await;
    let namespace = NamespaceIdent::new(format!("ns-{}", Uuid::new_v4()));
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "note", Type::Primitive(PrimitiveType::String)).into(),
        ])
        .build()
        .unwrap();
    let creation = TableCreation::builder()
        .name("t".to_string())
        .schema(schema)
        .format_version(FormatVersion::V1)
        .build();
    let table = catalog.create_table(&namespace, creation).await.unwrap();
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "a"), (2, "a")]).await;
    let b = data_file(&table, schema.clone(), &[(3, "b")]).await;
    let table = append(&catalog, &table, vec![a.clone(), b.clone()]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .upgrade_table_version()
        .set_format_version(FormatVersion::V2)
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    let deletes = key_deletes(&table, &[1]).await;
    let tx = Transaction::new(&table);
    let table = match tx
        .row_delta()
        .add_delete_files([deletes])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
    {
        Ok(t) => t,
        Err(e) => panic!("row delta on upgraded table failed: {e}"),
    };
    assert_eq!(read(&table).await, rows(&[(2, "a"), (3, "b")]));
    let tx = Transaction::new(&table);
    let table = match tx
        .overwrite()
        .delete_data_files([b])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
    {
        Ok(t) => t,
        Err(e) => panic!("overwrite on upgraded table failed: {e}"),
    };
    assert_eq!(read(&table).await, rows(&[(2, "a")]));
    assert_eq!(delete_files(&live_files(&table).await).len(), 1);
}

/// What a prepared schema change plus overwrite sends.
#[tokio::test]
async fn test_prepared_schema_change_and_overwrite_record_the_new_schema() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema, &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    let tx = Transaction::new(&table);
    let tx = tx
        .update_schema()
        .add_column(AddColumn::optional(
            "orders",
            Type::Primitive(PrimitiveType::Long),
        ))
        .apply(tx)
        .unwrap();
    let commit = tx
        .overwrite()
        .delete_data_files([a])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await
        .unwrap();
    let applied = catalog.update_table(commit).await.unwrap();
    let head = applied.metadata().current_snapshot().unwrap();
    assert_eq!(
        head.schema_id(),
        Some(applied.metadata().current_schema_id())
    );
}

#[tokio::test]
async fn test_delete_manifest_rewritten_after_promoting_the_partition_source() {
    let (catalog, table) = int_partitioned_table().await;
    let a = int_file(&table, 1, 1).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    // An equality delete on `id` in partition part=1, written while `part` is an int.
    let mut delete = equality_delete("memory:///int-part-delete.parquet", vec![1]);
    delete.partition = Struct::from_iter([Some(Literal::int(1))]);
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    let promoted = Schema::builder()
        .with_schema_id(1)
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "part", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()
        .unwrap();
    let table = catalog
        .update_table(
            TableCommit::builder()
                .ident(table.identifier().clone())
                .updates(vec![
                    TableUpdate::AddSchema { schema: promoted },
                    TableUpdate::SetCurrentSchema { schema_id: -1 },
                ])
                .requirements(vec![])
                .build(),
        )
        .await
        .unwrap();

    // Removing the only data file removes the delete; its manifest is written again.
    let table = overwrite(&catalog, &table, vec![a], vec![]).await;

    assert!(live_files(&table).await.is_empty());
    let removed = head_manifests(&table)
        .await
        .into_iter()
        .flat_map(|(_, entries)| entries)
        .find(|e| e.file_path() == delete.file_path())
        .unwrap();
    assert_eq!(removed.status(), ManifestStatus::Deleted);
    assert_eq!(
        removed.data_file.partition(),
        &Struct::from_iter([Some(Literal::long(1))])
    );
}

#[tokio::test]
async fn test_schema_change_after_an_overwrite_in_one_transaction_is_refused() {
    let (_catalog, table) = new_table().await;
    let tx = Transaction::new(&table);
    let tx = tx.overwrite().apply(tx).unwrap();
    let tx = tx
        .update_schema()
        .add_column(AddColumn::optional(
            "orders",
            Type::Primitive(PrimitiveType::Long),
        ))
        .apply(tx)
        .unwrap();

    let err = tx.prepare_commit().await.unwrap_err();

    assert_eq!(err.kind(), ErrorKind::PreconditionFailed);
}

#[tokio::test]
async fn test_row_delta_without_duplicate_check_reads_no_manifest() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a]).await;
    // Make the base manifest unreadable: only a pass that reads it can fail.
    for (m, _) in head_manifests(&table).await {
        table.file_io().delete(&m.manifest_path).await.unwrap();
    }
    let b = data_file(&table, schema, &[(2, "b")]).await;

    let tx = Transaction::new(&table);
    let checked = tx
        .row_delta()
        .add_data_files([b.clone()])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await;
    let tx = Transaction::new(&table);
    let unchecked = tx
        .row_delta()
        .with_check_duplicate(false)
        .add_data_files([b])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await;

    assert!(checked.is_err());
    assert!(unchecked.is_ok());
}

// ---------------------------------------------------------------------------
// Kept deletes, float promotion, many manifests, old specs and shared transactions
// ---------------------------------------------------------------------------

/// A position delete of row `pos` of `data`, written as a real Parquet file.
async fn position_delete_of(table: &Table, data: &DataFile, pos: i64) -> DataFile {
    let schema = Arc::new(
        Schema::builder()
            .with_fields(vec![
                NestedField::required(
                    2147483546,
                    "file_path",
                    Type::Primitive(PrimitiveType::String),
                )
                .into(),
                NestedField::required(2147483545, "pos", Type::Primitive(PrimitiveType::Long))
                    .into(),
            ])
            .build()
            .unwrap(),
    );
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let rows = RecordBatch::try_new(arrow, vec![
        Arc::new(StringArray::from(vec![data.file_path()])) as ArrayRef,
        Arc::new(Int64Array::from(vec![pos])) as ArrayRef,
    ])
    .unwrap();
    let mut writer = DataFileWriterBuilder::new(rolling(table, schema, "pos"))
        .build(None)
        .await
        .unwrap();
    writer.write(rows).await.unwrap();
    let mut file = writer.close().await.unwrap().remove(0);
    file.content = DataContentType::PositionDeletes;
    file
}

#[tokio::test]
async fn test_rewritten_delete_manifest_keeps_a_delete_that_still_applies() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "10")]).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    // One row delta: an equality delete of key 1, data file B, and a position delete of B's
    // first row, all at the same sequence number in one delete manifest.
    let eq = key_deletes(&table, &[1]).await;
    let b = data_file(&table, schema.clone(), &[(2, "b"), (3, "c")]).await;
    let pos = position_delete_of(&table, &b, 0).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([eq.clone(), pos.clone()])
        .add_data_files([b.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    let delete_seq = table
        .metadata()
        .current_snapshot()
        .unwrap()
        .sequence_number();
    assert_eq!(read(&table).await, rows(&[(3, "c")]));

    // B (sequence = the deletes') is the oldest live data: the equality delete goes (<=), the
    // position delete stays (<) and keeps applying to B.
    let table = overwrite(&catalog, &table, vec![a], vec![]).await;

    assert_eq!(read(&table).await, rows(&[(3, "c")]));
    let entries: Vec<ManifestEntry> = head_manifests(&table)
        .await
        .into_iter()
        .filter(|(m, _)| m.content == ManifestContentType::Deletes)
        .flat_map(|(_, entries)| entries)
        .collect();
    let kept = entries
        .iter()
        .find(|e| e.file_path() == pos.file_path())
        .unwrap();
    assert_eq!(kept.status(), ManifestStatus::Existing);
    assert_eq!(kept.sequence_number(), Some(delete_seq));
    assert_eq!(kept.file_sequence_number, Some(delete_seq));
    let gone = entries
        .iter()
        .find(|e| e.file_path() == eq.file_path())
        .unwrap();
    assert_eq!(gone.status(), ManifestStatus::Deleted);

    // A newer data file C stays live while B goes: the position delete is now below the floor.
    let c = data_file(&table, schema, &[(4, "d")]).await;
    let table = append(&catalog, &table, vec![c]).await;
    let table = overwrite(&catalog, &table, vec![b], vec![]).await;
    assert_eq!(read(&table).await, rows(&[(4, "d")]));
    assert!(delete_files(&live_files(&table).await).is_empty());
}

#[tokio::test]
async fn test_overwrite_after_promoting_a_float_partition_source() {
    let catalog = new_memory_catalog().await;
    let namespace = NamespaceIdent::new(format!("ns-{}", Uuid::new_v4()));
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "f", Type::Primitive(PrimitiveType::Float)).into(),
        ])
        .build()
        .unwrap();
    let creation = TableCreation::builder()
        .name("t".to_string())
        .schema(schema)
        .partition_spec(
            UnboundPartitionSpec::builder()
                .add_partition_field(2, "f", Transform::Identity)
                .unwrap()
                .build(),
        )
        .format_version(FormatVersion::V2)
        .build();
    let table = catalog.create_table(&namespace, creation).await.unwrap();
    let fake = |path: &str| {
        DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path(path.to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(10)
            .record_count(1)
            .partition(Struct::from_iter([Some(Literal::float(1.5_f32))]))
            .partition_spec_id(0)
            .build()
            .unwrap()
    };
    let (a, b) = (fake("memory:///f-a.parquet"), fake("memory:///f-b.parquet"));
    let table = append(&catalog, &table, vec![a.clone(), b.clone()]).await;
    let promoted = Schema::builder()
        .with_schema_id(1)
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "f", Type::Primitive(PrimitiveType::Double)).into(),
        ])
        .build()
        .unwrap();
    let table = catalog
        .update_table(
            TableCommit::builder()
                .ident(table.identifier().clone())
                .updates(vec![
                    TableUpdate::AddSchema { schema: promoted },
                    TableUpdate::SetCurrentSchema { schema_id: -1 },
                ])
                .requirements(vec![])
                .build(),
        )
        .await
        .unwrap();

    let table = overwrite(&catalog, &table, vec![b], vec![]).await;

    let kept = head_manifests(&table)
        .await
        .into_iter()
        .flat_map(|(_, entries)| entries)
        .find(|e| e.file_path() == a.file_path())
        .unwrap();
    assert_eq!(kept.status(), ManifestStatus::Existing);
    assert_eq!(
        kept.data_file.partition(),
        &Struct::from_iter([Some(Literal::double(1.5))])
    );
}

#[tokio::test]
async fn test_overwrite_across_more_manifests_than_its_concurrency_keeps_their_order() {
    let (catalog, mut table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let mut files = vec![];
    for i in 0..20 {
        let f = data_file(&table, schema.clone(), &[(i, "x")]).await;
        table = append(&catalog, &table, vec![f.clone()]).await;
        files.push(f);
    }
    let base_order: Vec<String> = head_manifests(&table)
        .await
        .into_iter()
        .map(|(_, entries)| entries[0].file_path().to_string())
        .collect();

    let table = overwrite(&catalog, &table, files, vec![]).await;

    let order: Vec<String> = head_manifests(&table)
        .await
        .into_iter()
        .map(|(_, entries)| entries[0].file_path().to_string())
        .collect();
    assert_eq!(order, base_order);
    assert!(live_files(&table).await.is_empty());
    assert!(read(&table).await.is_empty());
}

#[tokio::test]
async fn test_overwrite_rewrites_existing_entries_without_a_file_sequence_number() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let x = data_file(&table, schema.clone(), &[(9, "x")]).await;
    let table = append(&catalog, &table, vec![x]).await;
    // A manifest as an older writer leaves it: existing entries with no file sequence number.
    let f = data_file(&table, schema.clone(), &[(1, "f")]).await;
    let g = data_file(&table, schema, &[(2, "g")]).await;
    let metadata = table.metadata();
    let snapshot_id = 77_777;
    let location = metadata.metadata_location().unwrap();
    let mut writer = ManifestWriterBuilder::new(
        table
            .file_io()
            .new_output(format!("{location}/old-writer.avro"))
            .unwrap(),
        Some(snapshot_id),
        metadata.current_schema().clone(),
        metadata.default_partition_spec().as_ref().clone(),
    )
    .build_v2_data();
    let first = metadata.current_snapshot_id().unwrap();
    writer.add_existing_file(f.clone(), first, 1, None).unwrap();
    writer.add_existing_file(g.clone(), first, 1, None).unwrap();
    let manifest = writer.write_manifest_file().await.unwrap();
    let table = commit_manifests(&catalog, &table, snapshot_id, vec![manifest]).await;

    let table = overwrite(&catalog, &table, vec![g], vec![]).await;

    let kept = head_manifests(&table)
        .await
        .into_iter()
        .flat_map(|(_, entries)| entries)
        .find(|e| e.file_path() == f.file_path())
        .unwrap();
    assert_eq!(kept.status(), ManifestStatus::Existing);
    assert_eq!(kept.sequence_number(), Some(1));
    assert_eq!(kept.file_sequence_number, None);
}

/// Commits a snapshot whose manifest list is the head's manifests plus `extra`.
async fn commit_manifests(
    catalog: &impl Catalog,
    table: &Table,
    snapshot_id: i64,
    extra: Vec<ManifestFile>,
) -> Table {
    let metadata = table.metadata();
    let seq = metadata.next_sequence_number();
    let location = metadata.metadata_location().unwrap();
    let mut manifests = table
        .manifest_list_reader(metadata.current_snapshot().unwrap())
        .load()
        .await
        .unwrap()
        .entries()
        .to_vec();
    manifests.extend(extra);
    let list_path = format!("{location}/snap-{snapshot_id}-extra.avro");
    let out = table.file_io().new_output(&list_path).unwrap();
    let mut list = ManifestListWriter::v2(
        out.writer().await.unwrap(),
        snapshot_id,
        metadata.current_snapshot_id(),
        seq,
    );
    list.add_manifests(manifests.into_iter()).unwrap();
    list.close().await.unwrap();
    let snapshot = Snapshot::builder()
        .with_snapshot_id(snapshot_id)
        .with_parent_snapshot_id(metadata.current_snapshot_id())
        .with_sequence_number(seq)
        .with_timestamp_ms(chrono::Utc::now().timestamp_millis())
        .with_manifest_list(list_path)
        .with_schema_id(metadata.current_schema_id())
        .with_summary(Summary {
            operation: Operation::Append,
            additional_properties: HashMap::new(),
        })
        .build();
    let commit = TableCommit::builder()
        .ident(table.identifier().clone())
        .updates(vec![
            TableUpdate::AddSnapshot { snapshot },
            TableUpdate::SetSnapshotRef {
                ref_name: MAIN_BRANCH.to_string(),
                reference: SnapshotReference::new(
                    snapshot_id,
                    SnapshotRetention::branch(None, None, None),
                ),
            },
        ])
        .requirements(vec![])
        .build();
    catalog.update_table(commit).await.unwrap()
}

#[tokio::test]
async fn test_delete_under_an_old_spec_after_its_source_is_dropped_and_a_column_promoted() {
    let catalog = new_memory_catalog().await;
    let namespace = NamespaceIdent::new(format!("ns-{}", Uuid::new_v4()));
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::optional(2, "p", Type::Primitive(PrimitiveType::Int)).into(),
        ])
        .build()
        .unwrap();
    let creation = TableCreation::builder()
        .name("t".to_string())
        .schema(schema)
        .partition_spec(
            UnboundPartitionSpec::builder()
                .add_partition_field(2, "p", Transform::Identity)
                .unwrap()
                .build(),
        )
        .format_version(FormatVersion::V2)
        .build();
    let table = catalog.create_table(&namespace, creation).await.unwrap();
    let data = DataFileBuilder::default()
        .content(DataContentType::Data)
        .file_path("memory:///old-p-data.parquet".to_string())
        .file_format(DataFileFormat::Parquet)
        .file_size_in_bytes(10)
        .record_count(1)
        .partition(Struct::from_iter([Some(Literal::int(1))]))
        .partition_spec_id(0)
        .lower_bounds(HashMap::from([(1, Datum::int(1))]))
        .upper_bounds(HashMap::from([(1, Datum::int(1))]))
        .build()
        .unwrap();
    let table = append(&catalog, &table, vec![data.clone()]).await;
    // Unpartitioned default, then `p` dropped and `id` promoted to long.
    let table = set_default_spec(&catalog, &table, &[]).await;
    let promoted = Schema::builder()
        .with_schema_id(1)
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()
        .unwrap();
    let table = catalog
        .update_table(
            TableCommit::builder()
                .ident(table.identifier().clone())
                .updates(vec![
                    TableUpdate::AddSchema { schema: promoted },
                    TableUpdate::SetCurrentSchema { schema_id: -1 },
                ])
                .requirements(vec![])
                .build(),
        )
        .await
        .unwrap();
    // An equality delete under the old spec, with 8-byte bounds of the promoted `id`.
    let mut delete = equality_delete("memory:///old-p-delete.parquet", vec![1]);
    delete.partition_spec_id = 0;
    delete.partition = Struct::from_iter([Some(Literal::int(1))]);
    delete.lower_bounds = HashMap::from([(1, Datum::long(1))]);
    delete.upper_bounds = HashMap::from([(1, Datum::long(1))]);
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    let read_back = head_manifests(&table)
        .await
        .into_iter()
        .flat_map(|(_, entries)| entries)
        .find(|e| e.file_path() == delete.file_path())
        .unwrap();
    assert_eq!(read_back.data_file.lower_bounds()[&1], Datum::long(1));

    let table = overwrite(&catalog, &table, vec![data], vec![]).await;
    assert!(live_files(&table).await.is_empty());
}

#[tokio::test]
async fn test_overwrite_skips_delete_manifests_above_the_floor() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a]).await;
    let deletes = key_deletes(&table, &[5]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([deletes])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    let b = data_file(&table, schema.clone(), &[(2, "b")]).await;
    let table = append(&catalog, &table, vec![b.clone()]).await;
    // A stays live, so the floor is A's sequence, below the delete manifest's.
    for (m, _) in head_manifests(&table).await {
        if m.content == ManifestContentType::Deletes {
            table.file_io().delete(&m.manifest_path).await.unwrap();
        }
    }

    // An added file makes the duplicate check read every manifest.
    let c = data_file(&table, schema, &[(3, "c")]).await;
    let tx = Transaction::new(&table);
    let checked = tx
        .overwrite()
        .delete_data_files([b.clone()])
        .add_data_files([c])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await;
    let tx = Transaction::new(&table);
    let unchecked = tx
        .overwrite()
        .with_check_duplicate(false)
        .delete_data_files([b])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await;

    assert!(checked.is_err());
    assert!(unchecked.is_ok());
}

#[tokio::test]
async fn test_a_row_level_action_cannot_share_a_transaction_with_another_snapshot() {
    let (_catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "a")]).await;
    let b = data_file(&table, schema, &[(2, "b")]).await;

    let tx = Transaction::new(&table);
    let tx = tx.fast_append().add_data_files([a]).apply(tx).unwrap();
    let tx = tx
        .overwrite()
        .add_data_files([b.clone()])
        .apply(tx)
        .unwrap();
    let with_append = tx.prepare_commit().await.unwrap_err();

    let tx = Transaction::new(&table);
    let tx = tx.row_delta().add_data_files([b]).apply(tx).unwrap();
    let tx = tx.overwrite().apply(tx).unwrap();
    let two_row_level = tx.prepare_commit().await.unwrap_err();

    assert_eq!(with_append.kind(), ErrorKind::PreconditionFailed);
    assert_eq!(two_row_level.kind(), ErrorKind::PreconditionFailed);
}

// ---------------------------------------------------------------------------
// Skip boundary, delete-and-re-add, specs with two fields over one source
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_overwrite_reads_a_delete_manifest_at_the_floor() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    // The delete manifest's lowest sequence number is B's, which becomes the floor.
    let deletes = key_deletes(&table, &[1]).await;
    let b = data_file(&table, schema.clone(), &[(2, "b")]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([deletes])
        .add_data_files([b])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    let c = data_file(&table, schema, &[(3, "c")]).await;
    let table = append(&catalog, &table, vec![c]).await;
    for (m, _) in head_manifests(&table).await {
        if m.content == ManifestContentType::Deletes {
            table.file_io().delete(&m.manifest_path).await.unwrap();
        }
    }

    let tx = Transaction::new(&table);
    let result = tx
        .overwrite()
        .with_check_duplicate(false)
        .delete_data_files([a])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await;

    // Its equality delete may be pruned (sequence <= floor), so the manifest must be read.
    assert!(result.is_err());
}

#[tokio::test]
async fn test_a_path_cannot_be_deleted_and_added_in_one_snapshot() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema, &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    let tx = Transaction::new(&table);

    let err = tx
        .overwrite()
        .with_check_duplicate(false)
        .delete_data_files([a.clone()])
        .add_data_files([a])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await
        .unwrap_err();

    assert_eq!(err.kind(), ErrorKind::DataInvalid);
    assert!(err.message().contains("both deleted and added"), "{err}");
}

#[tokio::test]
async fn test_old_spec_with_two_fields_over_a_dropped_source() {
    let (catalog, table) = new_table().await;
    let table = catalog
        .update_table(
            TableCommit::builder()
                .ident(table.identifier().clone())
                .updates(vec![
                    TableUpdate::AddSpec {
                        spec: UnboundPartitionSpec::builder()
                            .add_partition_field(2, "note", Transform::Identity)
                            .unwrap()
                            .add_partition_field(2, "note_bucket", Transform::Bucket(16))
                            .unwrap()
                            .build(),
                    },
                    TableUpdate::SetDefaultSpec { spec_id: -1 },
                ])
                .requirements(vec![])
                .build(),
        )
        .await
        .unwrap();
    let spec_id = table.metadata().default_partition_spec_id();
    let spec = table.metadata().default_partition_spec().clone();
    let note_partition = Struct::from_iter(spec.fields().iter().map(|f| {
        create_transform_function(&f.transform)
            .unwrap()
            .transform_literal(&Datum::string("a"))
            .unwrap()
            .map(Literal::from)
    }));
    let mut data = position_delete("memory:///two-field-data.parquet");
    data.content = DataContentType::Data;
    data.partition_spec_id = spec_id;
    data.partition = note_partition.clone();
    let table = append(&catalog, &table, vec![data.clone()]).await;
    let table = set_default_spec(&catalog, &table, &[]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .update_schema()
        .delete_column("note")
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    let mut delete = equality_delete("memory:///two-field-delete.parquet", vec![1]);
    delete.partition_spec_id = spec_id;
    delete.partition = note_partition;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    let table = overwrite(&catalog, &table, vec![data], vec![]).await;

    assert!(live_files(&table).await.is_empty());
}

// ---------------------------------------------------------------------------
// Restored partition sources, manifest skipping and partition promotion on add
// ---------------------------------------------------------------------------

/// Sets `fields` as the table's current schema, as another writer could.
async fn set_current_schema(
    catalog: &impl Catalog,
    table: &Table,
    fields: Vec<NestedFieldRef>,
) -> Table {
    let schema = Schema::builder()
        .with_schema_id(table.metadata().current_schema_id() + 1)
        .with_fields(fields)
        .build()
        .unwrap();
    catalog
        .update_table(
            TableCommit::builder()
                .ident(table.identifier().clone())
                .updates(vec![
                    TableUpdate::AddSchema { schema },
                    TableUpdate::SetCurrentSchema { schema_id: -1 },
                ])
                .requirements(vec![])
                .build(),
        )
        .await
        .unwrap()
}

/// A format version 2 table with `schema`, partitioned by identity of each id in `sources`.
async fn table_with(schema: Schema, sources: &[(i32, &str)]) -> (impl Catalog, Table) {
    let catalog = new_memory_catalog().await;
    let namespace = NamespaceIdent::new(format!("ns-{}", Uuid::new_v4()));
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();
    let mut spec = UnboundPartitionSpec::builder();
    for (id, name) in sources {
        spec = spec
            .add_partition_field(*id, *name, Transform::Identity)
            .unwrap();
    }
    let creation = TableCreation::builder()
        .name("t".to_string())
        .schema(schema)
        .partition_spec(spec.build())
        .format_version(FormatVersion::V2)
        .build();
    let table = catalog.create_table(&namespace, creation).await.unwrap();
    (catalog, table)
}

fn fake_data(path: &str, partition: Struct) -> DataFile {
    DataFileBuilder::default()
        .content(DataContentType::Data)
        .file_path(path.to_string())
        .file_format(DataFileFormat::Parquet)
        .file_size_in_bytes(10)
        .record_count(1)
        .partition(partition)
        .partition_spec_id(0)
        .build()
        .unwrap()
}

#[tokio::test]
async fn test_restored_source_name_does_not_clash_with_a_nested_field() {
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "s.k", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()
        .unwrap();
    let (catalog, table) = table_with(schema, &[(2, "sk")]).await;
    let data = fake_data(
        "memory:///dotted-data.parquet",
        Struct::from_iter([Some(Literal::long(1))]),
    );
    let table = append(&catalog, &table, vec![data.clone()]).await;
    let table = set_default_spec(&catalog, &table, &[]).await;
    // The full name of the nested `k` is the dropped field's name.
    let k = NestedField::optional(4, "k", Type::Primitive(PrimitiveType::Long)).into();
    let table = set_current_schema(&catalog, &table, vec![
        NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
        NestedField::optional(3, "s", Type::Struct(StructType::new(vec![k]))).into(),
    ])
    .await;

    let table = overwrite(&catalog, &table, vec![data], vec![]).await;

    assert!(live_files(&table).await.is_empty());
}

#[tokio::test]
async fn test_unread_manifest_keeps_a_delete_that_applies_to_it() {
    let (catalog, table) = new_partitioned_table().await;
    let spec = table.metadata().default_partition_spec_id();
    let a = data_file_in(&table, spec, 1, &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a]).await;
    let b = data_file_in(&table, spec, 2, &[(2, "b")]).await;
    let table = append(&catalog, &table, vec![b.clone()]).await;
    let delete = key_delete_in(&table, spec, 1).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    // The manifest of partition id=1 is not read; its data still bounds which deletes apply.
    let table = overwrite(&catalog, &table, vec![b], vec![]).await;

    assert!(read(&table).await.is_empty());
    assert_eq!(delete_files(&live_files(&table).await).len(), 1);
}

#[tokio::test]
async fn test_overwrite_of_a_file_with_a_null_partition_value() {
    let (catalog, table) = int_partitioned_table().await;
    let data = fake_data("memory:///null-part.parquet", Struct::from_iter([None]));
    let other = fake_data(
        "memory:///part-one.parquet",
        Struct::from_iter([Some(Literal::int(1))]),
    );
    let table = append(&catalog, &table, vec![data.clone(), other]).await;

    let table = overwrite(&catalog, &table, vec![data], vec![]).await;

    let live = live_files(&table).await;
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].0, "memory:///part-one.parquet");
}

#[tokio::test]
async fn test_dropped_nested_sources_with_one_leaf_name() {
    let key = |id| NestedField::optional(id, "key", Type::Primitive(PrimitiveType::Long)).into();
    let long =
        |id, name: String| NestedField::optional(id, name, Type::Primitive(PrimitiveType::Long));
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "left", Type::Struct(StructType::new(vec![key(3)]))).into(),
            NestedField::optional(4, "mid", Type::Struct(StructType::new(vec![key(5)]))).into(),
            NestedField::optional(6, "right", Type::Struct(StructType::new(vec![key(7)]))).into(),
        ])
        .build()
        .unwrap();
    let (catalog, table) = table_with(schema, &[(3, "lkey"), (5, "mkey"), (7, "rkey")]).await;
    let partition = Struct::from_iter([1, 2, 3].map(|v| Some(Literal::long(v))));
    let data = fake_data("memory:///nested-data.parquet", partition.clone());
    let table = append(&catalog, &table, vec![data.clone()]).await;
    let table = set_default_spec(&catalog, &table, &[]).await;
    // Table creation assigns field ids afresh.
    let id_of = |name| {
        table
            .metadata()
            .current_schema()
            .field_id_by_name(name)
            .unwrap()
    };
    let (mid, right) = (id_of("mid.key"), id_of("right.key"));
    // The fallback names of the second and third `key` are taken too.
    let table = set_current_schema(&catalog, &table, vec![
        NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
        long(8, format!("_partition_source_{mid}")).into(),
        long(9, format!("_partition_source_{right}")).into(),
    ])
    .await;
    let mut delete = equality_delete("memory:///nested-delete.parquet", vec![1]);
    delete.partition = partition;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    let table = overwrite(&catalog, &table, vec![data], vec![]).await;

    assert!(live_files(&table).await.is_empty());
}

#[tokio::test]
async fn test_partial_overwrite_does_not_read_a_manifest_that_cannot_hold_the_file() {
    let (catalog, table) = new_partitioned_table().await;
    let spec = table.metadata().default_partition_spec_id();
    let a1 = data_file_in(&table, spec, 1, &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a1]).await;
    let untouched: Vec<String> = head_manifests(&table)
        .await
        .into_iter()
        .map(|(m, _)| m.manifest_path)
        .collect();
    let a2 = data_file_in(&table, spec, 2, &[(2, "b")]).await;
    let table = append(&catalog, &table, vec![a2.clone()]).await;
    // The manifest of partition id=1 cannot hold a2; it is unreadable from now on.
    for path in &untouched {
        table.file_io().delete(path).await.unwrap();
    }

    let table = overwrite(&catalog, &table, vec![a2], vec![]).await;

    // The untouched manifest is listed as it was, without having been read.
    let listed: Vec<String> = table
        .manifest_list_reader(table.metadata().current_snapshot().unwrap())
        .load()
        .await
        .unwrap()
        .entries()
        .iter()
        .map(|m| m.manifest_path.clone())
        .collect();
    assert!(untouched.iter().all(|p| listed.contains(p)));
}

#[tokio::test]
async fn test_partial_overwrite_does_not_read_a_manifest_of_null_partitions() {
    let (catalog, table) = int_partitioned_table().await;
    let null = fake_data("memory:///null-only.parquet", Struct::from_iter([None]));
    let table = append(&catalog, &table, vec![null]).await;
    let untouched: Vec<String> = head_manifests(&table)
        .await
        .into_iter()
        .map(|(m, _)| m.manifest_path)
        .collect();
    let one = fake_data(
        "memory:///one.parquet",
        Struct::from_iter([Some(Literal::int(1))]),
    );
    let table = append(&catalog, &table, vec![one.clone()]).await;
    // Every partition value in that manifest is null, so it cannot hold `one`.
    for path in &untouched {
        table.file_io().delete(path).await.unwrap();
    }

    let table = overwrite(&catalog, &table, vec![one], vec![]).await;

    let snapshot = table.metadata().current_snapshot().unwrap();
    let listed = table.manifest_list_reader(snapshot).load().await.unwrap();
    assert!(
        untouched
            .iter()
            .all(|p| listed.entries().iter().any(|m| &m.manifest_path == p))
    );
}

#[tokio::test]
async fn test_empty_row_delta_with_the_duplicate_check_reads_no_manifest() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema, &[(1, "a")]).await;
    let table = append(&catalog, &table, vec![a]).await;
    for (m, _) in head_manifests(&table).await {
        table.file_io().delete(&m.manifest_path).await.unwrap();
    }
    let tx = Transaction::new(&table);

    let result = tx
        .row_delta()
        .set_snapshot_properties(HashMap::from([("k".to_string(), "v".to_string())]))
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await;

    assert!(result.is_ok());
}

#[tokio::test]
async fn test_added_files_with_pre_promotion_partitions_are_promoted() {
    let (catalog, table) = int_partitioned_table().await;
    let table = set_current_schema(&catalog, &table, vec![
        NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
        NestedField::optional(2, "part", Type::Primitive(PrimitiveType::Long)).into(),
    ])
    .await;
    let data = fake_data(
        "memory:///pre-promotion-data.parquet",
        Struct::from_iter([Some(Literal::int(1))]),
    );
    let mut delete = equality_delete("memory:///pre-promotion-delete.parquet", vec![1]);
    delete.partition = Struct::from_iter([Some(Literal::int(1))]);
    let tx = Transaction::new(&table);

    let table = tx
        .row_delta()
        .add_data_files([data.clone()])
        .add_delete_files([delete.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    let entries: Vec<ManifestEntry> = head_manifests(&table)
        .await
        .into_iter()
        .flat_map(|(_, entries)| entries)
        .collect();
    for path in [data.file_path(), delete.file_path()] {
        let entry = entries.iter().find(|e| e.file_path() == path).unwrap();
        assert_eq!(
            entry.data_file.partition(),
            &Struct::from_iter([Some(Literal::long(1))]),
            "{path}"
        );
    }
}

#[tokio::test]
async fn test_old_spec_whose_source_was_promoted_then_dropped() {
    let (catalog, table) = int_partitioned_table().await;
    let data = fake_data(
        "memory:///promoted-dropped-data.parquet",
        Struct::from_iter([Some(Literal::int(1))]),
    );
    let table = append(&catalog, &table, vec![data.clone()]).await;
    let table = set_default_spec(&catalog, &table, &[]).await;
    let table = set_current_schema(&catalog, &table, vec![
        NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
        NestedField::optional(2, "part", Type::Primitive(PrimitiveType::Long)).into(),
    ])
    .await;
    let table = set_current_schema(&catalog, &table, vec![
        NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
    ])
    .await;
    // Under the newest schema that had `part`, it is a long; under the oldest, an int.
    let mut delete = equality_delete("memory:///promoted-dropped-delete.parquet", vec![1]);
    delete.partition = Struct::from_iter([Some(Literal::long(1))]);
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    let table = overwrite(&catalog, &table, vec![data], vec![]).await;

    assert!(live_files(&table).await.is_empty());
}

#[tokio::test]
async fn test_overwrite_deletes_every_live_data_file_without_a_list() {
    let (catalog, table, _a, _b, _deletes) = table_after_row_delta().await;
    let schema = table.metadata().current_schema().clone();
    let extra = data_file(&table, schema.clone(), &[(5, "e")]).await;
    let table = append(&catalog, &table, vec![extra]).await;
    let c = data_file(&table, schema, &[(3, "30")]).await;
    let tx = Transaction::new(&table);

    let table = tx
        .overwrite()
        .delete_all_data_files()
        .add_data_files([c.clone()])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    assert_eq!(read(&table).await, rows(&[(3, "30")]));
    let live = live_files(&table).await;
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].0, c.file_path());
    let head = table.metadata().current_snapshot().unwrap();
    assert_eq!(head.summary().operation, Operation::Overwrite);
    let props = &head.summary().additional_properties;
    assert_eq!(props["deleted-data-files"], "3");
    assert_eq!(props["removed-delete-files"], "1");
}

#[tokio::test]
async fn test_delete_all_refuses_re_adding_a_removed_path() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let b = data_file(&table, schema, &[(2, "b")]).await;
    let table = append(&catalog, &table, vec![b.clone()]).await;
    let tx = Transaction::new(&table);

    let err = tx
        .overwrite()
        .with_check_duplicate(false)
        .delete_all_data_files()
        .add_data_files([b])
        .apply(tx)
        .unwrap()
        .prepare_commit()
        .await
        .unwrap_err();

    assert_eq!(err.kind(), ErrorKind::DataInvalid);
    assert!(err.message().contains("both removed and added"), "{err}");
}

#[tokio::test]
async fn test_delete_all_under_an_old_spec_with_two_fields_over_a_dropped_source() {
    let (catalog, table) = new_table().await;
    let table = catalog
        .update_table(
            TableCommit::builder()
                .ident(table.identifier().clone())
                .updates(vec![
                    TableUpdate::AddSpec {
                        spec: UnboundPartitionSpec::builder()
                            .add_partition_field(2, "note", Transform::Identity)
                            .unwrap()
                            .add_partition_field(2, "note_bucket", Transform::Bucket(16))
                            .unwrap()
                            .build(),
                    },
                    TableUpdate::SetDefaultSpec { spec_id: -1 },
                ])
                .requirements(vec![])
                .build(),
        )
        .await
        .unwrap();
    let spec = table.metadata().default_partition_spec().clone();
    let mut data = position_delete("memory:///two-field-all.parquet");
    data.content = DataContentType::Data;
    data.partition_spec_id = spec.spec_id();
    data.partition = Struct::from_iter(spec.fields().iter().map(|f| {
        create_transform_function(&f.transform)
            .unwrap()
            .transform_literal(&Datum::string("a"))
            .unwrap()
            .map(Literal::from)
    }));
    let table = append(&catalog, &table, vec![data]).await;
    let table = set_default_spec(&catalog, &table, &[]).await;
    let tx = Transaction::new(&table);
    let table = tx
        .update_schema()
        .delete_column("note")
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    let tx = Transaction::new(&table);

    let table = tx
        .overwrite()
        .delete_all_data_files()
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    assert!(live_files(&table).await.is_empty());
}

// ---------------------------------------------------------------------------
// Delete files across a partition type promotion
// ---------------------------------------------------------------------------

async fn scan_ids(table: &Table) -> Vec<i64> {
    let batches: Vec<RecordBatch> = table
        .scan()
        .select(["id"])
        .build()
        .unwrap()
        .to_arrow()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut ids = vec![];
    for b in batches {
        let col = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        ids.extend(col.values().iter().copied());
    }
    ids.sort();
    ids
}

async fn promote_part(catalog: &impl Catalog, table: &Table) -> Table {
    let promoted = Schema::builder()
        .with_schema_id(1)
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "part", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()
        .unwrap();
    catalog
        .update_table(
            TableCommit::builder()
                .ident(table.identifier().clone())
                .updates(vec![
                    TableUpdate::AddSchema { schema: promoted },
                    TableUpdate::SetCurrentSchema { schema_id: -1 },
                ])
                .requirements(vec![])
                .build(),
        )
        .await
        .unwrap()
}

/// An equality delete in an untouched delete manifest (int partition) still applies to a kept
/// data file of a rewritten data manifest (promoted, long partition).
#[tokio::test]
async fn test_promoted_rewrite_still_matches_an_untouched_delete_manifest() {
    let (catalog, table) = int_partitioned_table().await;
    let a = int_file(&table, 1, 1).await;
    let b = int_file(&table, 2, 1).await;
    let table = append(&catalog, &table, vec![a.clone(), b.clone()]).await;
    // Equality delete of id = 1 in partition part = 1 (int), a real file.
    let schema = table.metadata().current_schema().clone();
    let config = EqualityDeleteWriterConfig::new(vec![1], schema.clone()).unwrap();
    let delete_schema =
        Arc::new(arrow_schema_to_schema(config.projected_arrow_schema_ref()).unwrap());
    let key = PartitionKey::new(
        table.metadata().default_partition_spec().as_ref().clone(),
        schema.clone(),
        Struct::from_iter([Some(Literal::int(1))]),
    );
    let mut writer =
        EqualityDeleteFileWriterBuilder::new(rolling(&table, delete_schema, "eqdel"), config)
            .build(Some(key))
            .await
            .unwrap();
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let del_batch = RecordBatch::try_new(arrow, vec![
        Arc::new(Int64Array::from(vec![1i64])) as ArrayRef,
        Arc::new(arrow_array::Int32Array::from(vec![1])) as ArrayRef,
    ])
    .unwrap();
    writer.write(del_batch).await.unwrap();
    let delete = writer.close().await.unwrap().remove(0);
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    assert_eq!(scan_ids(&table).await, vec![2]);
    let table = promote_part(&catalog, &table).await;
    assert_eq!(scan_ids(&table).await, vec![2]);

    // Remove B only: A's manifest is rewritten with Long(1); the delete manifest stays Int(1).
    let table = overwrite(&catalog, &table, vec![b], vec![]).await;
    assert!(scan_ids(&table).await.is_empty());
}

/// After a promotion, a row delta's equality delete applies to older data in an untouched
/// pre-promotion manifest.
#[tokio::test]
async fn test_row_delta_after_promotion_applies_to_older_data() {
    let (catalog, table) = int_partitioned_table().await;
    let a = int_file(&table, 1, 1).await;
    let table = append(&catalog, &table, vec![a.clone()]).await;
    let table = promote_part(&catalog, &table).await;
    let schema = table.metadata().current_schema().clone();
    let config = EqualityDeleteWriterConfig::new(vec![1], schema.clone()).unwrap();
    let delete_schema =
        Arc::new(arrow_schema_to_schema(config.projected_arrow_schema_ref()).unwrap());
    let key = PartitionKey::new(
        table.metadata().default_partition_spec().as_ref().clone(),
        schema.clone(),
        Struct::from_iter([Some(Literal::long(1))]),
    );
    let mut writer =
        EqualityDeleteFileWriterBuilder::new(rolling(&table, delete_schema, "eqdel"), config)
            .build(Some(key))
            .await
            .unwrap();
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let del_batch = RecordBatch::try_new(arrow, vec![
        Arc::new(Int64Array::from(vec![1i64])) as ArrayRef,
        Arc::new(Int64Array::from(vec![1i64])) as ArrayRef,
    ])
    .unwrap();
    writer.write(del_batch).await.unwrap();
    let delete = writer.close().await.unwrap().remove(0);
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    assert!(scan_ids(&table).await.is_empty());
}

/// Float identity partition: data in an old Float manifest, row delta after promotion writes a
/// Double-partitioned equality delete. Checks the reader's float widening end to end.
#[tokio::test]
async fn test_float_partition_delete_after_promotion_applies_to_older_data() {
    let catalog = new_memory_catalog().await;
    let namespace = NamespaceIdent::new(format!("ns-{}", Uuid::new_v4()));
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "f", Type::Primitive(PrimitiveType::Float)).into(),
        ])
        .build()
        .unwrap();
    let creation = TableCreation::builder()
        .name("t".to_string())
        .schema(schema.clone())
        .partition_spec(
            UnboundPartitionSpec::builder()
                .add_partition_field(2, "f", Transform::Identity)
                .unwrap()
                .build(),
        )
        .format_version(FormatVersion::V2)
        .build();
    let table = catalog.create_table(&namespace, creation).await.unwrap();
    let schema = table.metadata().current_schema().clone();
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let batch = RecordBatch::try_new(arrow, vec![
        Arc::new(Int64Array::from(vec![1i64])) as ArrayRef,
        Arc::new(arrow_array::Float32Array::from(vec![1.5f32])) as ArrayRef,
    ])
    .unwrap();
    let key = PartitionKey::new(
        table.metadata().default_partition_spec().as_ref().clone(),
        schema.clone(),
        Struct::from_iter([Some(Literal::float(1.5f32))]),
    );
    let mut writer = DataFileWriterBuilder::new(rolling(&table, schema.clone(), "data"))
        .build(Some(key))
        .await
        .unwrap();
    writer.write(batch).await.unwrap();
    let a = writer.close().await.unwrap().remove(0);
    let table = append(&catalog, &table, vec![a]).await;
    let promoted = Schema::builder()
        .with_schema_id(1)
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "f", Type::Primitive(PrimitiveType::Double)).into(),
        ])
        .build()
        .unwrap();
    let table = catalog
        .update_table(
            TableCommit::builder()
                .ident(table.identifier().clone())
                .updates(vec![
                    TableUpdate::AddSchema { schema: promoted },
                    TableUpdate::SetCurrentSchema { schema_id: -1 },
                ])
                .requirements(vec![])
                .build(),
        )
        .await
        .unwrap();
    assert_eq!(scan_ids(&table).await, vec![1]);
    let schema = table.metadata().current_schema().clone();
    let config = EqualityDeleteWriterConfig::new(vec![1], schema.clone()).unwrap();
    let delete_schema =
        Arc::new(arrow_schema_to_schema(config.projected_arrow_schema_ref()).unwrap());
    let key = PartitionKey::new(
        table.metadata().default_partition_spec().as_ref().clone(),
        schema.clone(),
        Struct::from_iter([Some(Literal::double(1.5))]),
    );
    let mut writer =
        EqualityDeleteFileWriterBuilder::new(rolling(&table, delete_schema, "eqdel"), config)
            .build(Some(key))
            .await
            .unwrap();
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let del_batch = RecordBatch::try_new(arrow, vec![
        Arc::new(Int64Array::from(vec![1i64])) as ArrayRef,
        Arc::new(arrow_array::Float64Array::from(vec![1.5f64])) as ArrayRef,
    ])
    .unwrap();
    writer.write(del_batch).await.unwrap();
    let delete = writer.close().await.unwrap().remove(0);
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files([delete])
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();
    let ids = scan_ids(&table).await;
    assert!(ids.is_empty());
}

/// A table `(id long, p double)` partitioned by identity of `p`.
async fn double_partitioned_table() -> (impl Catalog, Table) {
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "p", Type::Primitive(PrimitiveType::Double)).into(),
        ])
        .build()
        .unwrap();
    table_with(schema, &[(2, "p")]).await
}

/// `rows` of `(id, p)` written through a `FanoutWriter` as data or as equality deletes on `id`.
async fn fanout_files(
    table: &Table,
    rows: &[(i64, f64)],
    deletes: bool,
    merge_zeros: bool,
) -> Vec<DataFile> {
    let schema = table.metadata().current_schema().clone();
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let ids: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
    let ps: Vec<f64> = rows.iter().map(|(_, p)| *p).collect();
    let batch = RecordBatch::try_new(arrow, vec![
        Arc::new(Int64Array::from(ids)) as ArrayRef,
        Arc::new(arrow_array::Float64Array::from(ps)) as ArrayRef,
    ])
    .unwrap();
    let parts = if merge_zeros {
        split_merging_zeros(table, &batch)
    } else {
        let spec = table.metadata().default_partition_spec().clone();
        RecordBatchPartitionSplitter::try_new_with_computed_values(schema.clone(), spec)
            .unwrap()
            .split(&batch)
            .unwrap()
    };
    if deletes {
        let config = EqualityDeleteWriterConfig::new(vec![1], schema.clone()).unwrap();
        let delete_schema =
            Arc::new(arrow_schema_to_schema(config.projected_arrow_schema_ref()).unwrap());
        let builder =
            EqualityDeleteFileWriterBuilder::new(rolling(table, delete_schema, "eqdel"), config);
        let mut writer = FanoutWriter::new(builder);
        for (key, batch) in parts {
            writer.write(key, batch).await.unwrap();
        }
        writer.close().await.unwrap()
    } else {
        let mut writer =
            FanoutWriter::new(DataFileWriterBuilder::new(rolling(table, schema, "data")));
        for (key, batch) in parts {
            writer.write(key, batch).await.unwrap();
        }
        writer.close().await.unwrap()
    }
}

/// A batch of `(id, p)` split as older writers did: zeros of both signs under the first one seen.
fn split_merging_zeros(table: &Table, batch: &RecordBatch) -> Vec<(PartitionKey, RecordBatch)> {
    let column = batch.column(1);
    let values: Vec<Literal> = match column.data_type() {
        arrow_schema::DataType::Float32 => column
            .as_any()
            .downcast_ref::<arrow_array::Float32Array>()
            .unwrap()
            .values()
            .iter()
            .map(|v| Literal::float(*v))
            .collect(),
        _ => column
            .as_any()
            .downcast_ref::<arrow_array::Float64Array>()
            .unwrap()
            .values()
            .iter()
            .map(|v| Literal::double(*v))
            .collect(),
    };
    let mut groups: Vec<(Struct, Vec<bool>)> = vec![];
    for (row, value) in values.into_iter().enumerate() {
        let partition = Struct::from_iter([Some(value)]);
        let group = match groups.iter().position(|(p, _)| *p == partition) {
            Some(group) => group,
            None => {
                groups.push((partition, vec![false; batch.num_rows()]));
                groups.len() - 1
            }
        };
        groups[group].1[row] = true;
    }
    let schema = table.metadata().current_schema().clone();
    let spec = table.metadata().default_partition_spec().as_ref().clone();
    groups
        .into_iter()
        .map(|(partition, rows)| {
            let key = PartitionKey::new(spec.clone(), schema.clone(), partition);
            let rows = arrow_array::BooleanArray::from(rows);
            (
                key,
                arrow_select::filter::filter_record_batch(batch, &rows).unwrap(),
            )
        })
        .collect()
}

/// The bit pattern of a partition's single double value; `Struct` equality ignores a zero's sign.
fn double_bits(partition: &Struct) -> u64 {
    match partition.fields() {
        [Some(Literal::Primitive(PrimitiveLiteral::Double(v)))] => v.0.to_bits(),
        other => panic!("not a single double: {other:?}"),
    }
}

/// Known limitation: a file older writers wrote under -0.0 may hold 0.0 rows, and a delete
/// under 0.0 no longer reaches them.
#[tokio::test]
async fn test_equality_delete_in_the_other_zero_partition_misses_an_older_file() {
    let (catalog, table) = double_partitioned_table().await;
    let data = fanout_files(&table, &[(1, -0.0), (2, 0.0)], false, true).await;
    let deletes = fanout_files(&table, &[(2, 0.0)], true, true).await;
    // Older writers put both rows under partition -0.0, the delete under +0.0.
    assert_eq!(data.len(), 1);
    assert_eq!(double_bits(data[0].partition()), (-0.0_f64).to_bits());
    assert_eq!(double_bits(deletes[0].partition()), 0.0_f64.to_bits());
    let table = append(&catalog, &table, data).await;
    let tx = Transaction::new(&table);
    let table = tx
        .row_delta()
        .add_delete_files(deletes)
        .apply(tx)
        .unwrap()
        .commit(&catalog)
        .await
        .unwrap();

    assert_eq!(scan_ids(&table).await, vec![1, 2]);
}

/// An equality delete on `id` of the rows `(id, p)`, written under partition `p`.
async fn equality_delete_under(table: &Table, rows: &[(i64, f64)], p: f64) -> DataFile {
    let schema = table.metadata().current_schema().clone();
    let config = EqualityDeleteWriterConfig::new(vec![1], schema.clone()).unwrap();
    let delete_schema =
        Arc::new(arrow_schema_to_schema(config.projected_arrow_schema_ref()).unwrap());
    let spec = table.metadata().default_partition_spec().as_ref().clone();
    let key = PartitionKey::new(
        spec,
        schema.clone(),
        Struct::from_iter([Some(Literal::double(p))]),
    );
    let mut writer =
        EqualityDeleteFileWriterBuilder::new(rolling(table, delete_schema, "eqdel"), config)
            .build(Some(key))
            .await
            .unwrap();
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let batch = RecordBatch::try_new(arrow, vec![
        Arc::new(Int64Array::from_iter_values(rows.iter().map(|(id, _)| *id))) as ArrayRef,
        Arc::new(arrow_array::Float64Array::from_iter_values(
            rows.iter().map(|(_, p)| *p),
        )) as ArrayRef,
    ])
    .unwrap();
    writer.write(batch).await.unwrap();
    writer.close().await.unwrap().remove(0)
}

/// The rows of a table `(id long, p double)` as `id` and the bit pattern of `p`.
async fn scan_id_and_p_bits(table: &Table) -> Vec<(i64, u64)> {
    let batches: Vec<RecordBatch> = table
        .scan()
        .build()
        .unwrap()
        .to_arrow()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut out = vec![];
    for b in batches {
        let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        let ps = b
            .column(1)
            .as_any()
            .downcast_ref::<arrow_array::Float64Array>()
            .unwrap();
        for i in 0..b.num_rows() {
            out.push((ids.value(i), ps.value(i).to_bits()));
        }
    }
    out.sort();
    out
}

async fn add_deletes(catalog: &impl Catalog, table: &Table, deletes: Vec<DataFile>) -> Table {
    let tx = Transaction::new(table);
    tx.row_delta()
        .add_delete_files(deletes)
        .apply(tx)
        .unwrap()
        .commit(catalog)
        .await
        .unwrap()
}

/// Rows `(7, -0.0)` and `(7, 0.0)` in partitions -0.0 and 0.0, as a writer that keeps the two
/// zeros apart writes them, then an equality delete of `id` = 7 under -0.0.
async fn delete_under_negative_zero_of_two_zero_partitions() -> Table {
    let (catalog, table) = double_partitioned_table().await;
    let data = vec![
        one_row_file(&table, 7, -0.0).await,
        one_row_file(&table, 7, 0.0).await,
    ];
    let table = append(&catalog, &table, data).await;
    let delete = equality_delete_under(&table, &[(7, -0.0)], -0.0).await;
    add_deletes(&catalog, &table, vec![delete]).await
}

#[tokio::test]
async fn test_equality_delete_on_id_stays_in_its_zero_partition() {
    let table = delete_under_negative_zero_of_two_zero_partitions().await;

    assert_eq!(scan_id_and_p_bits(&table).await, vec![(
        7,
        0.0_f64.to_bits()
    )]);
}

#[tokio::test]
async fn test_equality_delete_of_one_zero_row_through_the_writers() {
    let (catalog, table) = double_partitioned_table().await;
    let data = fanout_files(&table, &[(7, -0.0), (7, 0.0)], false, false).await;
    let table = append(&catalog, &table, data).await;
    let deletes = fanout_files(&table, &[(7, -0.0)], true, false).await;
    let table = add_deletes(&catalog, &table, deletes).await;

    assert_eq!(scan_id_and_p_bits(&table).await, vec![(
        7,
        0.0_f64.to_bits()
    )]);
}

// ---------------------------------------------------------------------------
// Partition filters across a partition type promotion
// ---------------------------------------------------------------------------

/// `(id long, p <narrow>)` partitioned by identity(p).
async fn table_partitioned_by(narrow: PrimitiveType) -> (impl Catalog, Table) {
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "p", Type::Primitive(narrow)).into(),
        ])
        .build()
        .unwrap();
    table_with(schema, &[(2, "p")]).await
}

/// A data file of the row `(id, p)`, with `p` written as the current type of the column.
async fn one_row_file(table: &Table, id: i64, p: f64) -> DataFile {
    let schema = table.metadata().current_schema().clone();
    let (column, value): (ArrayRef, Literal) =
        match schema.field_by_id(2).unwrap().field_type.as_ref() {
            Type::Primitive(PrimitiveType::Int) => (
                Arc::new(arrow_array::Int32Array::from(vec![p as i32])),
                Literal::int(p as i32),
            ),
            Type::Primitive(PrimitiveType::Long) => (
                Arc::new(Int64Array::from(vec![p as i64])),
                Literal::long(p as i64),
            ),
            Type::Primitive(PrimitiveType::Float) => (
                Arc::new(arrow_array::Float32Array::from(vec![p as f32])),
                Literal::float(p as f32),
            ),
            _ => (
                Arc::new(arrow_array::Float64Array::from(vec![p])),
                Literal::double(p),
            ),
        };
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let batch = RecordBatch::try_new(arrow, vec![
        Arc::new(Int64Array::from(vec![id])) as ArrayRef,
        column,
    ])
    .unwrap();
    let spec = table.metadata().default_partition_spec().as_ref().clone();
    let key = PartitionKey::new(spec, schema.clone(), Struct::from_iter([Some(value)]));
    let mut writer = DataFileWriterBuilder::new(rolling(table, schema, "data"))
        .build(Some(key))
        .await
        .unwrap();
    writer.write(batch).await.unwrap();
    writer.close().await.unwrap().remove(0)
}

/// Rows `(1, 1)` and `(2, 2)` written as `narrow`, then `p` promoted to `wide`, then `(3, 1)`.
async fn rows_across_a_promotion(
    narrow: PrimitiveType,
    wide: PrimitiveType,
    one: f64,
    two: f64,
) -> Table {
    let (catalog, table) = table_partitioned_by(narrow).await;
    let files = vec![
        one_row_file(&table, 1, one).await,
        one_row_file(&table, 2, two).await,
    ];
    let table = append(&catalog, &table, files).await;
    let table = set_current_schema(&catalog, &table, vec![
        NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
        NestedField::optional(2, "p", Type::Primitive(wide)).into(),
    ])
    .await;
    let c = one_row_file(&table, 3, one).await;
    append(&catalog, &table, vec![c]).await
}

async fn filtered_rows(table: &Table, filter: Predicate) -> Vec<(i64, String)> {
    let batches: Vec<RecordBatch> = table
        .scan()
        .with_filter(filter)
        .build()
        .unwrap()
        .to_arrow()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut out = vec![];
    for b in batches {
        let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        let ps =
            arrow_cast::display::ArrayFormatter::try_new(b.column(1).as_ref(), &Default::default())
                .unwrap();
        for i in 0..b.num_rows() {
            out.push((ids.value(i), ps.value(i).to_string()));
        }
    }
    out.sort();
    out
}

#[tokio::test]
async fn test_partition_filter_after_promoting_an_int_source() {
    let table = rows_across_a_promotion(PrimitiveType::Int, PrimitiveType::Long, 1.0, 2.0).await;
    let p = || Reference::new("p");

    let expected = rows(&[(1, "1"), (3, "1")]);
    assert_eq!(
        filtered_rows(&table, p().equal_to(Datum::long(1))).await,
        expected
    );
    assert_eq!(
        filtered_rows(&table, p().less_than(Datum::long(2))).await,
        expected
    );
    assert_eq!(
        filtered_rows(&table, p().is_in([Datum::long(1), Datum::long(7)])).await,
        expected
    );
}

#[tokio::test]
async fn test_partition_filter_after_promoting_a_float_source() {
    let table =
        rows_across_a_promotion(PrimitiveType::Float, PrimitiveType::Double, 1.5, 2.5).await;
    let p = || Reference::new("p");

    let expected = rows(&[(1, "1.5"), (3, "1.5")]);
    assert_eq!(
        filtered_rows(&table, p().equal_to(Datum::double(1.5))).await,
        expected
    );
    assert_eq!(
        filtered_rows(&table, p().less_than(Datum::double(2.0))).await,
        expected
    );
    assert_eq!(
        filtered_rows(&table, p().is_in([Datum::double(1.5), Datum::double(7.0)])).await,
        expected
    );
}

// ---------------------------------------------------------------------------
// Partition values that are zero or NaN
// ---------------------------------------------------------------------------

fn ids(rows: Vec<(i64, String)>) -> Vec<i64> {
    rows.into_iter().map(|(id, _)| id).collect()
}

/// Rows `(1, column[0])`, `(2, column[1])`, ... partitioned by identity of `p`, split as older
/// writers did.
async fn zeros_through_the_partitioning_writers(column: ArrayRef, clustered: bool) -> Table {
    let narrow = match column.data_type() {
        arrow_schema::DataType::Float32 => PrimitiveType::Float,
        _ => PrimitiveType::Double,
    };
    let (catalog, table) = table_partitioned_by(narrow).await;
    let schema = table.metadata().current_schema().clone();
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let ids: Vec<i64> = (1..=column.len() as i64).collect();
    let batch = RecordBatch::try_new(arrow, vec![
        Arc::new(Int64Array::from(ids)) as ArrayRef,
        column,
    ])
    .unwrap();
    let files = write_parts(&table, split_merging_zeros(&table, &batch), clustered).await;
    append(&catalog, &table, files).await
}

/// `parts` written as data files through a `ClusteredWriter` or a `FanoutWriter`.
async fn write_parts(
    table: &Table,
    parts: Vec<(PartitionKey, RecordBatch)>,
    clustered: bool,
) -> Vec<DataFile> {
    let schema = table.metadata().current_schema().clone();
    let builder = DataFileWriterBuilder::new(rolling(table, schema, "data"));
    if clustered {
        let mut writer = ClusteredWriter::new(builder);
        for (key, batch) in parts {
            writer.write(key, batch).await.unwrap();
        }
        writer.close().await.unwrap()
    } else {
        let mut writer = FanoutWriter::new(builder);
        for (key, batch) in parts {
            writer.write(key, batch).await.unwrap();
        }
        writer.close().await.unwrap()
    }
}

fn doubles(values: &[f64]) -> ArrayRef {
    Arc::new(arrow_array::Float64Array::from(values.to_vec()))
}

/// Asserts the ids each filter returns.
async fn assert_filtered(table: &Table, cases: Vec<(Predicate, Vec<i64>)>, context: &str) {
    for (filter, expected) in cases {
        let message = format!("{context}: {filter}");
        assert_eq!(
            ids(filtered_rows(table, filter).await),
            expected,
            "{message}"
        );
    }
}

#[tokio::test]
async fn test_writers_keep_zero_partitions_apart() {
    let values = [-0.0, 0.0, -0.0, f64::NAN, -f64::NAN];
    for clustered in [false, true] {
        let (_catalog, table) = table_partitioned_by(PrimitiveType::Double).await;
        let schema = table.metadata().current_schema().clone();
        let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
        let batch = RecordBatch::try_new(arrow, vec![
            Arc::new(Int64Array::from_iter_values(1..=5)) as ArrayRef,
            doubles(&values),
        ])
        .unwrap();
        let spec = table.metadata().default_partition_spec().clone();
        let parts = RecordBatchPartitionSplitter::try_new_with_computed_values(schema, spec)
            .unwrap()
            .split(&batch)
            .unwrap();
        let files = write_parts(&table, parts, clustered).await;

        // One file per zero sign, each holding only rows of its sign; one file for every NaN.
        let mut counts: Vec<(u64, u64)> = files
            .iter()
            .map(|f| (double_bits(f.partition()), f.record_count()))
            .collect();
        counts.sort();
        let mut expected = vec![
            (0.0_f64.to_bits(), 1),
            ((-0.0_f64).to_bits(), 2),
            (f64::NAN.to_bits(), 2),
        ];
        expected.sort();
        assert_eq!(counts, expected, "clustered {clustered}");
    }
}

#[tokio::test]
async fn test_clustered_writer_refuses_a_reopened_zero_or_nan_partition() {
    let (_catalog, table) = table_partitioned_by(PrimitiveType::Double).await;
    let schema = table.metadata().current_schema().clone();
    let arrow = Arc::new(schema_to_arrow_schema(&schema).unwrap());
    let spec = table.metadata().default_partition_spec().as_ref().clone();
    // The second sequence is the order `f64::total_cmp` gives: -NaN first, NaN last.
    for values in [[-0.0, 0.0, -0.0], [-f64::NAN, 1.0, f64::NAN]] {
        let mut writer = ClusteredWriter::new(DataFileWriterBuilder::new(rolling(
            &table,
            schema.clone(),
            "data",
        )));
        let mut results = vec![];
        for (id, p) in (1..).zip(values) {
            let key = PartitionKey::new(
                spec.clone(),
                schema.clone(),
                Struct::from_iter([Some(Literal::double(p))]),
            );
            let batch = RecordBatch::try_new(arrow.clone(), vec![
                Arc::new(Int64Array::from(vec![id])) as ArrayRef,
                doubles(&[p]),
            ])
            .unwrap();
            results.push(writer.write(key, batch).await.map_err(|e| e.to_string()));
        }

        assert!(results[0].is_ok() && results[1].is_ok(), "{values:?}");
        assert!(
            results[2]
                .as_ref()
                .unwrap_err()
                .contains("previously closed"),
            "{values:?}"
        );
    }
}

#[tokio::test]
async fn test_partition_filters_on_zeros_grouped_by_the_writers() {
    let p = || Reference::new("p");
    let d = Datum::double;

    for clustered in [false, true] {
        let table =
            zeros_through_the_partitioning_writers(doubles(&[-0.0, 0.0, 2.5]), clustered).await;
        // The writers put -0.0 and 0.0 in one file whose partition value is -0.0.
        let partitions: Vec<Struct> = head_manifests(&table)
            .await
            .into_iter()
            .flat_map(|(_, entries)| entries)
            .map(|e| e.data_file.partition().clone())
            .collect();
        assert_eq!(partitions.len(), 2);
        assert!(
            partitions
                .iter()
                .any(|p| double_bits(p) == (-0.0_f64).to_bits())
        );

        for (filter, expected) in [
            (p().equal_to(d(0.0)), vec![2]),
            (p().equal_to(d(-0.0)), vec![1]),
            (p().is_in([d(0.0), d(7.0)]), vec![2]),
            (p().not_equal_to(d(0.0)), vec![1, 3]),
            (p().not_equal_to(d(-0.0)), vec![2, 3]),
            (p().is_not_in([d(0.0), d(7.0)]), vec![1, 3]),
        ] {
            let message = format!("clustered {clustered}: {filter}");
            assert_eq!(
                ids(filtered_rows(&table, filter).await),
                expected,
                "{message}"
            );
        }
    }
}

#[tokio::test]
async fn test_partition_filters_on_a_manifest_of_zeros_alone() {
    let p = || Reference::new("p");
    let d = Datum::double;

    // Both zeros under one partition value, whichever comes first, and summary bounds of it.
    for (values, positive, negative) in [([-0.0, 0.0], 2, 1), ([0.0, -0.0], 1, 2)] {
        for clustered in [false, true] {
            let table = zeros_through_the_partitioning_writers(doubles(&values), clustered).await;
            let cases = vec![
                (p().equal_to(d(0.0)), vec![positive]),
                (p().is_in([d(0.0), d(7.0)]), vec![positive]),
                (p().equal_to(d(-0.0)), vec![negative]),
                (p().is_in([d(-0.0), d(7.0)]), vec![negative]),
                (p().less_than(d(0.0)), vec![negative]),
                (p().greater_than_or_equal_to(d(0.0)), vec![positive]),
                (p().greater_than(d(-0.0)), vec![positive]),
                (p().is_in([d(-0.0), d(-7.0)]), vec![negative]),
            ];
            assert_filtered(&table, cases, &format!("{values:?} clustered {clustered}")).await;
        }
    }
}

#[tokio::test]
async fn test_range_filters_on_zeros_grouped_by_the_writers() {
    let p = || Reference::new("p");
    let d = Datum::double;

    for (values, positive, negative) in [([-0.0, 0.0, 2.5], 2, 1), ([0.0, -0.0, 2.5], 1, 2)] {
        for clustered in [false, true] {
            let table = zeros_through_the_partitioning_writers(doubles(&values), clustered).await;
            let cases = vec![
                (p().greater_than_or_equal_to(d(0.0)), vec![positive, 3]),
                (p().greater_than(d(-0.0)), vec![positive, 3]),
                (p().less_than(d(0.0)), vec![negative]),
                (p().less_than_or_equal_to(d(-0.0)), vec![negative]),
            ];
            assert_filtered(&table, cases, &format!("{values:?} clustered {clustered}")).await;
        }
    }
}

#[tokio::test]
async fn test_not_equal_on_float_zeros_grouped_by_the_writers() {
    let p = || Reference::new("p");
    let column: ArrayRef = Arc::new(arrow_array::Float32Array::from(vec![-0.0_f32, 0.0, 2.5]));

    let table = zeros_through_the_partitioning_writers(column, false).await;

    let cases = vec![(p().not_equal_to(Datum::float(0.0_f32)), vec![1, 3])];
    assert_filtered(&table, cases, "float").await;
}

#[tokio::test]
async fn test_filters_on_a_float_file_of_zeros_alone() {
    let p = || Reference::new("p");
    let f = |v: f32| Datum::float(v);
    let column: ArrayRef = Arc::new(arrow_array::Float32Array::from(vec![-0.0_f32, 0.0]));

    let table = zeros_through_the_partitioning_writers(column, false).await;

    let cases = vec![
        (p().equal_to(f(0.0)), vec![2]),
        (p().greater_than_or_equal_to(f(0.0)), vec![2]),
        (p().is_in([f(7.0), f(0.0)]), vec![2]),
    ];
    assert_filtered(&table, cases, "float").await;
}

#[tokio::test]
async fn test_partition_filters_on_a_promoted_negative_zero() {
    let p = || Reference::new("p");
    let d = Datum::double;

    // Rows (1, -0.0) and (2, 2.5) written as float, then (3, -0.0) after `p` became a double.
    let table =
        rows_across_a_promotion(PrimitiveType::Float, PrimitiveType::Double, -0.0, 2.5).await;
    for (filter, expected) in [
        (p().not_equal_to(d(0.0)), vec![1, 2, 3]),
        (p().is_not_in([d(0.0), d(7.0)]), vec![1, 2, 3]),
        (p().equal_to(d(0.0)), vec![]),
        (p().is_in([d(0.0), d(7.0)]), vec![]),
        (p().equal_to(d(-0.0)), vec![1, 3]),
        (p().is_in([d(-0.0), d(7.0)]), vec![1, 3]),
        (p().not_equal_to(d(-0.0)), vec![2]),
        (p().is_not_in([d(-0.0), d(7.0)]), vec![2]),
    ] {
        let message = filter.to_string();
        assert_eq!(
            ids(filtered_rows(&table, filter).await),
            expected,
            "{message}"
        );
    }
}

// ---------------------------------------------------------------------------
// Row filters and page indexes on data files written before a promotion
// ---------------------------------------------------------------------------

/// Ids of the rows `filter` returns, with page-index row selection on or off.
async fn filtered_ids(table: &Table, filter: Predicate, row_selection: bool) -> Vec<i64> {
    let batches: Vec<RecordBatch> = table
        .scan()
        .with_filter(filter)
        .with_row_selection_enabled(row_selection)
        .build()
        .unwrap()
        .to_arrow()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut ids: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            ids.values().to_vec()
        })
        .collect();
    ids.sort();
    ids
}

#[tokio::test]
async fn test_filter_out_of_the_old_range_after_promoting_an_int_source() {
    let table = rows_across_a_promotion(PrimitiveType::Int, PrimitiveType::Long, 1.0, 2.0).await;
    let p = || Reference::new("p");

    for row_selection in [false, true] {
        assert_eq!(
            filtered_ids(
                &table,
                p().less_than(Datum::long(3_000_000_000_i64)),
                row_selection
            )
            .await,
            vec![1, 2, 3]
        );
        assert_eq!(
            filtered_ids(
                &table,
                p().not_equal_to(Datum::long(3_000_000_000_i64)),
                row_selection
            )
            .await,
            vec![1, 2, 3]
        );
    }
}

#[tokio::test]
async fn test_filter_keeps_a_float_that_widens_above_the_literal() {
    let table =
        rows_across_a_promotion(PrimitiveType::Float, PrimitiveType::Double, 1.1, 2.5).await;
    let p = || Reference::new("p");

    // 1.1f32 widens to 1.100000023841858, above the double 1.1; the new row holds 1.1 exactly.
    for row_selection in [false, true] {
        assert_eq!(
            filtered_ids(&table, p().greater_than(Datum::double(1.1)), row_selection).await,
            vec![1, 2]
        );
    }
}

#[tokio::test]
async fn test_page_index_selection_after_promoting_an_int_source() {
    let table = rows_across_a_promotion(PrimitiveType::Int, PrimitiveType::Long, 1.0, 2.0).await;
    let p = || Reference::new("p");

    assert_eq!(
        filtered_ids(&table, p().less_than(Datum::long(2)), true).await,
        vec![1, 3]
    );
    assert_eq!(
        filtered_ids(&table, p().is_in([Datum::long(1), Datum::long(7)]), true).await,
        vec![1, 3]
    );
}

#[derive(Clone, Copy, PartialEq)]
enum RowLevel {
    RowDelta,
    Overwrite,
}

/// A replacement of key 1 and a staged snapshot tagged `authority`, in one commit and in the
/// given order; returns the base, the table after the commit and the staged snapshot id.
async fn replacement_with_rotation(kind: RowLevel, rotation_first: bool) -> (Table, Table, i64) {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "10")]).await;
    let b = data_file(&table, schema.clone(), &[(2, "20")]).await;
    let base = append(&catalog, &table, vec![a.clone(), b]).await;
    let added = data_file(&base, schema, &[(1, "25")]).await;
    let deletes = key_deletes(&base, &[1]).await;
    let staged_id = 7;

    let rotate = |tx: Transaction| {
        let tx = tx
            .fast_append()
            .stage_only()
            .set_snapshot_id(staged_id)
            .set_snapshot_properties(HashMap::from([("rotation".into(), "true".into())]))
            .apply(tx)
            .unwrap();
        tx.manage_snapshots()
            .create_tag("authority", staged_id)
            .apply(tx)
            .unwrap()
    };
    let replace = |tx: Transaction| match kind {
        RowLevel::RowDelta => tx
            .row_delta()
            .add_delete_files([deletes.clone()])
            .add_data_files([added.clone()])
            .apply(tx)
            .unwrap(),
        RowLevel::Overwrite => tx
            .overwrite()
            .delete_data_files([a.clone()])
            .add_data_files([added.clone()])
            .apply(tx)
            .unwrap(),
    };
    let tx = Transaction::new(&base);
    let tx = if rotation_first {
        replace(rotate(tx))
    } else {
        rotate(replace(tx))
    };
    let commit = tx.prepare_commit().await.unwrap();

    assert_eq!(commit.requirements().len(), 3);
    assert!(
        commit
            .requirements()
            .contains(&crate::TableRequirement::RefSnapshotIdMatch {
                r#ref: MAIN_BRANCH.to_string(),
                snapshot_id: base.metadata().current_snapshot_id(),
            })
    );
    assert!(
        commit
            .requirements()
            .contains(&crate::TableRequirement::RefSnapshotIdMatch {
                r#ref: "authority".to_string(),
                snapshot_id: None,
            })
    );
    let after = catalog.update_table(commit).await.unwrap();
    (base, after, staged_id)
}

#[tokio::test]
async fn test_row_level_action_and_a_staged_tag_snapshot_in_one_commit_in_either_order() {
    for kind in [RowLevel::RowDelta, RowLevel::Overwrite] {
        for rotation_first in [false, true] {
            let (base, after, staged_id) = replacement_with_rotation(kind, rotation_first).await;
            let base_id = base.metadata().current_snapshot_id();
            let head = after.metadata().current_snapshot().unwrap();
            let staged = after.metadata().snapshot_for_ref("authority").unwrap();

            assert_eq!(staged.snapshot_id(), staged_id);
            assert_eq!(head.parent_snapshot_id(), base_id);
            assert_eq!(head.summary().operation, Operation::Overwrite);
            assert_eq!(read(&after).await, rows(&[(1, "25"), (2, "20")]));
            let rows_at_tag = read_at(&after, Some(staged_id)).await;
            if rotation_first {
                assert_eq!(staged.parent_snapshot_id(), base_id);
                assert_eq!(head.sequence_number(), staged.sequence_number() + 1);
                assert_eq!(rows_at_tag, rows(&[(1, "10"), (2, "20")]));
            } else {
                assert_eq!(staged.parent_snapshot_id(), Some(head.snapshot_id()));
                assert_eq!(staged.sequence_number(), head.sequence_number() + 1);
                assert_eq!(rows_at_tag, rows(&[(1, "25"), (2, "20")]));
            }
        }
    }
}

#[tokio::test]
async fn test_row_level_action_and_an_append_to_main_still_cannot_share_a_transaction() {
    let (catalog, table) = new_table().await;
    let schema = table.metadata().current_schema().clone();
    let a = data_file(&table, schema.clone(), &[(1, "10")]).await;
    let base = append(&catalog, &table, vec![a.clone()]).await;
    let added = data_file(&base, schema, &[(1, "25")]).await;
    let tx = Transaction::new(&base);
    let tx = tx
        .overwrite()
        .delete_data_files([a])
        .add_data_files([added.clone()])
        .apply(tx)
        .unwrap();
    let other = data_file(&base, base.metadata().current_schema().clone(), &[(
        3, "30",
    )])
    .await;
    let tx = tx.fast_append().add_data_files([other]).apply(tx).unwrap();

    let err = tx.prepare_commit().await.unwrap_err();

    assert_eq!(
        err.message(),
        "An overwrite or row delta cannot share a transaction with another action that moves main"
    );
}
