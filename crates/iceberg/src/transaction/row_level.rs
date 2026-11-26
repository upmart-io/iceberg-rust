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

//! Row-level snapshots of the overwrite and row delta actions: validation before any I/O, then
//! a bounded, streaming pass over the base manifests that writes the touched ones again.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use futures::{StreamExt, TryStreamExt, stream};

use crate::error::Result;
use crate::spec::{
    DataContentType, DataFile, DataFileFormat, Datum, FieldSummary, FormatVersion, Literal,
    ManifestContentType, ManifestEntry, ManifestFile, NestedField, NestedFieldRef,
    PartitionGroupKey, PartitionSpec, PrimitiveLiteral, PrimitiveType, Schema, SchemaRef,
    SnapshotSummaryCollector, Struct, StructType, TableMetadata, Type,
};
use crate::table::Table;
use crate::transaction::snapshot::SnapshotProducer;
use crate::{Error, ErrorKind};

/// Manifests read or written at once by a row-level snapshot.
const MANIFEST_CONCURRENCY: usize = 16;

/// What a row-level action asks for.
pub(crate) struct RowLevelRequest<'a> {
    pub(crate) added_data_files: &'a [DataFile],
    pub(crate) added_delete_files: &'a [DataFile],
    pub(crate) deleted_data_files: &'a [DataFile],
    /// Delete every live data file of the base snapshot.
    pub(crate) delete_all: bool,
    /// Remove delete files that can no longer apply to a live data file.
    pub(crate) prune_deletes: bool,
    /// Refuse added files that the base snapshot already holds.
    pub(crate) check_duplicate: bool,
}

/// A validated row-level request, ready for [`write_row_level_manifests`].
pub(crate) struct RowLevelPlan {
    to_delete: HashSet<String>,
    /// Distinct partitions of the files to delete, by partition spec id.
    to_delete_partitions: HashMap<i32, HashSet<PartitionGroupKey>>,
    delete_all: bool,
    /// Paths of every added data and delete file.
    added: HashSet<String>,
    added_data_files: Vec<DataFile>,
    added_delete_files: Vec<DataFile>,
    prune_deletes: bool,
    check_duplicate: bool,
}

/// Files with distinct paths, keeping the first of each.
pub(crate) fn dedupe(files: &[DataFile]) -> Vec<DataFile> {
    let mut seen = HashSet::with_capacity(files.len());
    files
        .iter()
        .filter(|f| seen.insert(f.file_path.as_str()))
        .cloned()
        .collect()
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::DataInvalid, message)
}

/// The schema to bind `spec` to: the current schema, plus any source field of the spec that the
/// current schema no longer has, as the newest schema holding it declares it.
///
/// Columns keep their current (possibly promoted) types, so bounds written under it decode; an
/// old spec whose source column was dropped still gets its partition type.
fn schema_for_spec(metadata: &TableMetadata, spec: &PartitionSpec) -> Result<SchemaRef> {
    let current = metadata.current_schema();
    // A source may feed several partition fields (identity and bucket of one column).
    let mut missing: Vec<i32> = spec
        .fields()
        .iter()
        .map(|f| f.source_id)
        .filter(|id| current.field_by_id(*id).is_none())
        .collect();
    missing.sort_unstable();
    missing.dedup();
    if missing.is_empty() {
        return Ok(current.clone());
    }
    let mut schemas: Vec<&SchemaRef> = metadata.schemas_iter().collect();
    schemas.sort_by_key(|s| std::cmp::Reverse(s.schema_id()));
    let mut fields: Vec<NestedFieldRef> = current.as_struct().fields().to_vec();
    // Full names, so that a restored name cannot clash with a nested field either.
    let mut names: HashSet<String> = current.field_id_to_name_map().values().cloned().collect();
    for id in missing {
        let field = schemas
            .iter()
            .find_map(|s| s.field_by_id(id))
            .ok_or_else(|| {
                invalid(format!(
                    "No schema of the table holds field {id}, a source of partition spec {}",
                    spec.spec_id()
                ))
            })?;
        // Restored at the top level under a free name; partition types are found by field id.
        let name = [field.name.clone(), format!("_partition_source_{id}")]
            .into_iter()
            .chain((1..).map(|n| format!("_partition_source_{id}_{n}")))
            .find(|name| !names.contains(name))
            .unwrap_or_default();
        names.insert(name.clone());
        fields.push(NestedField::optional(id, name, field.field_type.as_ref().clone()).into());
    }
    Ok(Arc::new(
        Schema::builder()
            .with_schema_id(current.schema_id())
            .with_identifier_field_ids(current.identifier_field_ids())
            .with_fields(fields)
            .build()?,
    ))
}

/// A spec of the table with its bound schema and partition type.
fn bound_spec(
    metadata: &TableMetadata,
    spec_id: i32,
) -> Result<(PartitionSpec, SchemaRef, StructType)> {
    let spec = metadata
        .partition_spec_by_id(spec_id)
        .ok_or_else(|| invalid(format!("Table has no partition spec {spec_id}")))?;
    let schema = schema_for_spec(metadata, spec)?;
    let partition_type = spec.partition_type(&schema)?;
    Ok((spec.as_ref().clone(), schema, partition_type))
}

/// A literal of a type `ty` was promoted from (int to long, float to double), as `ty`.
fn promote_literal(ty: &PrimitiveType, literal: PrimitiveLiteral) -> PrimitiveLiteral {
    match (ty, literal) {
        (PrimitiveType::Long, PrimitiveLiteral::Int(v)) => PrimitiveLiteral::Long(v.into()),
        (PrimitiveType::Double, PrimitiveLiteral::Float(v)) => {
            PrimitiveLiteral::Double(f64::from(v.0).into())
        }
        (_, literal) => literal,
    }
}

/// What a manifest's partition summary says of the non-null values of one field.
enum SummaryValues {
    /// The summary cannot settle it.
    Unknown,
    AllNull,
    Range(Datum, Datum),
}

/// A manifest's partition `summaries` decoded as `partition_type`, with each field's
/// `contains_null`; `None` when there are none to decode.
fn decode_summaries(
    summaries: Option<&[FieldSummary]>,
    partition_type: &StructType,
) -> Option<Vec<(bool, SummaryValues)>> {
    let summaries = summaries?;
    if summaries.len() != partition_type.fields().len() {
        return None;
    }
    let decode = |bytes: &[u8], ty: &PrimitiveType| Datum::try_from_bytes(bytes, ty.clone()).ok();
    let fields = summaries.iter().zip(partition_type.fields());
    Some(
        fields
            .map(|(summary, field)| {
                let ty = field.field_type.as_primitive_type();
                let values = match (ty, &summary.lower_bound, &summary.upper_bound) {
                    // NaN and signed zeros make floating-point bounds unsafe to compare.
                    (None | Some(PrimitiveType::Float | PrimitiveType::Double), _, _) => {
                        SummaryValues::Unknown
                    }
                    (Some(_), None, None) => SummaryValues::AllNull,
                    (Some(ty), Some(lower), Some(upper)) => {
                        match (decode(lower, ty), decode(upper, ty)) {
                            (Some(lower), Some(upper)) => SummaryValues::Range(lower, upper),
                            _ => SummaryValues::Unknown,
                        }
                    }
                    _ => SummaryValues::Unknown,
                };
                (summary.contains_null, values)
            })
            .collect(),
    )
}

/// Whether a manifest with the decoded `summaries` can hold a file of `partition`; anything the
/// summaries cannot settle counts as possible.
fn may_hold(
    summaries: Option<&[(bool, SummaryValues)]>,
    partition: &Struct,
    partition_type: &StructType,
) -> bool {
    let Some(summaries) = summaries else {
        return true;
    };
    if summaries.len() != partition.fields().len() {
        return true;
    }
    let mut fields = partition.iter().zip(summaries).zip(partition_type.fields());
    fields.all(|((value, (contains_null, values)), field)| {
        let Some(value) = value else {
            return *contains_null;
        };
        let SummaryValues::Range(lower, upper) = values else {
            return matches!(values, SummaryValues::Unknown);
        };
        let (Some(ty), Some(literal)) = (
            field.field_type.as_primitive_type(),
            value.as_primitive_literal(),
        ) else {
            return true;
        };
        let datum = Datum::new(ty.clone(), promote_literal(ty, literal));
        !(datum < *lower || datum > *upper)
    })
}

/// Brings a partition written before a type promotion of its source (int to long, float to
/// double) to the partition type of the bound schema, as readers project it.
fn promote_partition(file: &mut DataFile, partition_type: &StructType) -> Result<()> {
    let mismatch = || {
        invalid(format!(
            "Partition of {} does not match partition spec {}",
            file.file_path(),
            file.partition_spec_id
        ))
    };
    if file.partition.fields().len() != partition_type.fields().len() {
        return Err(mismatch());
    }
    let mut values = Vec::with_capacity(partition_type.fields().len());
    for (value, field) in file.partition.iter().zip(partition_type.fields()) {
        let Some(value) = value else {
            values.push(None);
            continue;
        };
        let ty = field.field_type.as_primitive_type().ok_or_else(mismatch)?;
        let literal = value.as_primitive_literal().ok_or_else(mismatch)?;
        let literal = promote_literal(ty, literal);
        if !ty.compatible(&literal) {
            return Err(mismatch());
        }
        values.push(Some(Literal::Primitive(literal)));
    }
    file.partition = Struct::from_iter(values);
    Ok(())
}

/// The type of field `id` under `ty`, and whether a list or map encloses it.
fn find_field(ty: &Type, id: i32, in_collection: bool) -> Option<(&Type, bool)> {
    match ty {
        Type::Struct(s) => s.fields().iter().find_map(|f| {
            if f.id == id {
                Some((f.field_type.as_ref(), in_collection))
            } else {
                find_field(&f.field_type, id, in_collection)
            }
        }),
        Type::List(l) => {
            if l.element_field.id == id {
                Some((l.element_field.field_type.as_ref(), true))
            } else {
                find_field(&l.element_field.field_type, id, true)
            }
        }
        Type::Map(m) => [&m.key_field, &m.value_field].into_iter().find_map(|f| {
            if f.id == id {
                Some((f.field_type.as_ref(), true))
            } else {
                find_field(&f.field_type, id, true)
            }
        }),
        _ => None,
    }
}

/// Checks equality field ids as the spec asks: primitive, not floating point, not in a list or map.
fn validate_equality_ids(schema: &SchemaRef, path: &str, ids: &[i32]) -> Result<()> {
    if ids.is_empty() {
        return Err(invalid(format!(
            "Equality delete file {path} has no equality ids"
        )));
    }
    let root = Type::Struct(schema.as_struct().clone());
    for id in ids {
        let usable = match find_field(&root, *id, false) {
            Some((Type::Primitive(p), false)) => {
                !matches!(p, PrimitiveType::Float | PrimitiveType::Double)
            }
            _ => false,
        };
        if !usable {
            return Err(invalid(format!(
                "Equality delete file {path} names field {id}, which is not a non-floating-point primitive field outside lists and maps"
            )));
        }
    }
    Ok(())
}

/// Checks a delete file's content, equality ids and format, and fits its partition to its spec.
fn validate_delete_file(metadata: &TableMetadata, file: &mut DataFile) -> Result<()> {
    let path = file.file_path().to_string();
    let has_equality_ids = file
        .equality_ids
        .as_ref()
        .is_some_and(|ids| !ids.is_empty());
    match file.content_type() {
        DataContentType::Data => {
            return Err(invalid(format!("{path} is a data file, not a delete file")));
        }
        DataContentType::EqualityDeletes => {
            if file.file_format() == DataFileFormat::Puffin {
                return Err(invalid(format!(
                    "Equality delete file {path} cannot be a Puffin file"
                )));
            }
            validate_equality_ids(
                metadata.current_schema(),
                &path,
                file.equality_ids.as_deref().unwrap_or_default(),
            )?;
        }
        DataContentType::PositionDeletes => {
            if has_equality_ids {
                return Err(invalid(format!(
                    "Position delete file {path} has equality ids"
                )));
            }
            if file.file_format() == DataFileFormat::Puffin {
                return Err(Error::new(
                    ErrorKind::FeatureUnsupported,
                    format!("Deletion vector {path} needs format version 3"),
                ));
            }
        }
    }
    let (_, _, partition_type) = bound_spec(metadata, file.partition_spec_id)?;
    promote_partition(file, &partition_type)
}

/// Checks an added data file's content and spec, and fits its partition to the default spec.
///
/// As for delete files, a partition written before a promotion of its source is promoted.
fn validate_data_file(metadata: &TableMetadata, file: &mut DataFile) -> Result<()> {
    if file.content_type() != DataContentType::Data {
        return Err(invalid(format!(
            "{} has no data content; only data files can be added as data files",
            file.file_path()
        )));
    }
    if file.partition_spec_id != metadata.default_partition_spec_id() {
        return Err(invalid(format!(
            "Data file {} has partition spec {}, not the table's default {}",
            file.file_path(),
            file.partition_spec_id,
            metadata.default_partition_spec_id()
        )));
    }
    let (_, _, partition_type) = bound_spec(metadata, file.partition_spec_id)?;
    promote_partition(file, &partition_type)
}

/// Validates a row-level request against the table metadata; reads no file.
pub(crate) fn plan(table: &Table, request: RowLevelRequest<'_>) -> Result<RowLevelPlan> {
    let metadata = table.metadata();
    if metadata.format_version() != FormatVersion::V2 {
        return Err(Error::new(
            ErrorKind::FeatureUnsupported,
            "Overwrite and row delta support only format version 2",
        ));
    }
    if let Some(f) = request
        .deleted_data_files
        .iter()
        .find(|f| f.content_type() != DataContentType::Data)
    {
        return Err(invalid(format!(
            "{} is a delete file; only data files can be deleted",
            f.file_path()
        )));
    }
    let mut added_delete_files = dedupe(request.added_delete_files);
    for file in &mut added_delete_files {
        validate_delete_file(metadata, file)?;
    }
    let mut added_data_files = dedupe(request.added_data_files);
    for file in &mut added_data_files {
        validate_data_file(metadata, file)?;
    }
    let data_paths: HashSet<&str> = added_data_files.iter().map(|f| f.file_path()).collect();
    if let Some(f) = added_delete_files
        .iter()
        .find(|f| data_paths.contains(f.file_path()))
    {
        return Err(invalid(format!(
            "{} is added both as a data file and as a delete file",
            f.file_path()
        )));
    }
    let added: HashSet<String> = added_data_files
        .iter()
        .chain(&added_delete_files)
        .map(|f| f.file_path.clone())
        .collect();
    let to_delete: HashSet<String> = request
        .deleted_data_files
        .iter()
        .map(|f| f.file_path.clone())
        .collect();
    // Removing and adding one path in one snapshot would let snapshot expiry delete a live file.
    if let Some(path) = to_delete.iter().find(|p| added.contains(*p)) {
        return Err(invalid(format!(
            "{path} is both deleted and added in one snapshot"
        )));
    }
    let mut to_delete_partitions: HashMap<i32, HashSet<PartitionGroupKey>> = HashMap::new();
    for file in request.deleted_data_files {
        to_delete_partitions
            .entry(file.partition_spec_id)
            .or_default()
            .insert(PartitionGroupKey::new(file.partition.clone()));
    }
    Ok(RowLevelPlan {
        to_delete,
        to_delete_partitions,
        delete_all: request.delete_all,
        added,
        added_data_files,
        added_delete_files,
        prune_deletes: request.prune_deletes,
        check_duplicate: request.check_duplicate,
    })
}

impl RowLevelPlan {
    /// The added data files, validated and with their partitions fitted to the default spec.
    pub(crate) fn added_data_files(&self) -> &[DataFile] {
        &self.added_data_files
    }
}

/// The manifests of the base snapshot, from its manifest list.
pub(crate) async fn base_manifests(table: &Table) -> Result<Vec<ManifestFile>> {
    match table.metadata().current_snapshot() {
        Some(snapshot) => Ok(table
            .manifest_list_reader(snapshot)
            .load()
            .await?
            .entries()
            .to_vec()),
        None => Ok(vec![]),
    }
}

/// Whether a live delete entry can no longer apply to a data file of at least `min_live` data
/// sequence number; an entry without a sequence number is kept.
fn cannot_apply(entry: &ManifestEntry, min_live: Option<i64>) -> bool {
    let Some(seq) = entry.sequence_number() else {
        return false;
    };
    let Some(min_live) = min_live else {
        return true;
    };
    match entry.content_type() {
        DataContentType::EqualityDeletes => seq <= min_live,
        DataContentType::PositionDeletes => seq < min_live,
        DataContentType::Data => false,
    }
}

/// What one base manifest contributes after its pass.
#[derive(Default)]
struct Pass {
    /// The manifest the snapshot lists in its place: itself, its rewrite, or none.
    manifest: Option<ManifestFile>,
    found: Vec<String>,
    duplicates: Vec<String>,
    named_as_data: Vec<String>,
    min_live_sequence: Option<i64>,
}

fn has_live_files(m: &ManifestFile) -> bool {
    m.has_added_files() || m.has_existing_files()
}

/// Reads one base manifest, checks it, and writes it again when it holds a removed file.
async fn pass_manifest(
    producer: &SnapshotProducer<'_>,
    plan: &RowLevelPlan,
    base: ManifestFile,
    min_live_sequence: Option<i64>,
    collector: &Mutex<SnapshotSummaryCollector>,
) -> Result<Pass> {
    let table = producer.table;
    let is_deletes = base.content == ManifestContentType::Deletes;
    let manifest = table.manifest_reader().read(&base).await?;
    let mut pass = Pass::default();
    let mut removed: HashSet<&str> = HashSet::new();
    for e in manifest.entries().iter().filter(|e| e.is_alive()) {
        let path = e.file_path();
        if plan.check_duplicate && plan.added.contains(path) {
            pass.duplicates.push(path.to_string());
        }
        if is_deletes {
            if plan.to_delete.contains(path) {
                pass.named_as_data.push(path.to_string());
            }
            if plan.prune_deletes && cannot_apply(e, min_live_sequence) {
                removed.insert(path);
            }
        } else if plan.to_delete.contains(path) {
            pass.found.push(path.to_string());
            removed.insert(path);
        } else if plan.delete_all {
            // Paths are recorded only when named, so a full overwrite holds none per file.
            removed.insert(path);
        } else {
            let seq = e.sequence_number().ok_or_else(|| {
                invalid(format!("Live data file {path} has no data sequence number"))
            })?;
            pass.min_live_sequence = Some(pass.min_live_sequence.map_or(seq, |m| m.min(seq)));
        }
    }
    if let Some(path) = removed.iter().find(|p| plan.added.contains(**p)) {
        return Err(invalid(format!(
            "{path} is both removed and added in one snapshot"
        )));
    }
    if removed.is_empty() {
        pass.manifest = has_live_files(&base).then_some(base);
        return Ok(pass);
    }

    let (spec, schema, partition_type) = bound_spec(table.metadata(), base.partition_spec_id)?;
    let spec_ref = Arc::new(spec.clone());
    let mut writer = producer.new_manifest_writer(base.content, spec, schema.clone())?;
    for e in manifest.entries().iter().filter(|e| e.is_alive()) {
        let mut file = e.data_file.clone();
        promote_partition(&mut file, &partition_type)?;
        let seq = e.sequence_number().ok_or_else(|| {
            invalid(format!(
                "Live file {} has no sequence number",
                e.file_path()
            ))
        })?;
        if removed.contains(e.file_path()) {
            collector
                .lock()
                .map_err(|_| Error::new(ErrorKind::Unexpected, "Summary collector poisoned"))?
                .remove_file(&file, schema.clone(), spec_ref.clone());
            writer.add_delete_file(file, seq, e.file_sequence_number)?;
        } else {
            let snapshot_id = e.snapshot_id().ok_or_else(|| {
                invalid(format!("Live file {} has no snapshot id", e.file_path()))
            })?;
            writer.add_existing_file(file, snapshot_id, seq, e.file_sequence_number)?;
        }
    }
    pass.manifest = Some(writer.write_manifest_file().await?);
    Ok(pass)
}

/// Passes `manifests` (index, manifest) with bounded concurrency, in order; a manifest is read
/// when `read` says its entries are needed, or when it is a delete manifest pruning could touch.
async fn pass_all(
    producer: &SnapshotProducer<'_>,
    plan: &RowLevelPlan,
    manifests: Vec<(usize, ManifestFile)>,
    read: &(dyn Fn(&ManifestFile) -> bool + Sync),
    min_live_sequence: Option<i64>,
    collector: &Mutex<SnapshotSummaryCollector>,
) -> Result<Vec<(usize, Pass)>> {
    stream::iter(manifests)
        .map(|(i, base)| async move {
            // A delete manifest whose lowest sequence number is above the floor holds no entry
            // that pruning could remove.
            let prunable = plan.prune_deletes
                && base.content == ManifestContentType::Deletes
                && min_live_sequence.is_none_or(|floor| base.min_sequence_number <= floor);
            if !(read(&base) || prunable) {
                // An unread data manifest still bounds the floor through its manifest-list entry.
                let live = has_live_files(&base);
                return Ok((i, Pass {
                    min_live_sequence: (live && base.content == ManifestContentType::Data)
                        .then_some(base.min_sequence_number),
                    manifest: live.then_some(base),
                    ..Pass::default()
                }));
            }
            let pass = pass_manifest(producer, plan, base, min_live_sequence, collector).await?;
            Ok::<_, Error>((i, pass))
        })
        .buffered(MANIFEST_CONCURRENCY)
        .try_collect()
        .await
}

/// Writes the manifests of a row-level snapshot and counts its removed and added delete files.
///
/// Data manifests are passed first, which gives the lowest live data sequence number; delete
/// manifests are passed with it, so that delete files that can no longer apply are removed.
/// Each touched manifest is read, filtered and written within the bounded concurrency. The
/// result keeps the base manifests' order, then the added data and delete manifests. A check
/// that fails after a manifest was written leaves that manifest unreferenced.
pub(crate) async fn write_row_level_manifests(
    producer: &SnapshotProducer<'_>,
    base_manifests: Vec<ManifestFile>,
    plan: RowLevelPlan,
    collector: &mut SnapshotSummaryCollector,
) -> Result<Vec<ManifestFile>> {
    let metadata = producer.table.metadata();
    let check_added = plan.check_duplicate && !plan.added.is_empty();
    // A data manifest is read when it can hold a named file, as its partition summaries tell.
    let bound_types: HashMap<i32, StructType> = plan
        .to_delete_partitions
        .keys()
        .map(|id| Ok((*id, bound_spec(metadata, *id)?.2)))
        .collect::<Result<_>>()?;
    let read_data = |m: &ManifestFile| {
        check_added
            || plan.delete_all
            || plan
                .to_delete_partitions
                .get(&m.partition_spec_id)
                .zip(bound_types.get(&m.partition_spec_id))
                .is_some_and(|(partitions, ty)| {
                    let summaries = decode_summaries(m.partitions.as_deref(), ty);
                    partitions
                        .iter()
                        .any(|p| may_hold(summaries.as_deref(), p.partition(), ty))
                })
    };
    let shared = Mutex::new(std::mem::take(collector));

    let (data, deletes): (Vec<_>, Vec<_>) = base_manifests
        .into_iter()
        .enumerate()
        .partition(|(_, m)| m.content == ManifestContentType::Data);
    let mut passes = pass_all(producer, &plan, data, &read_data, None, &shared).await?;
    let min_live_sequence = passes.iter().filter_map(|(_, p)| p.min_live_sequence).min();
    let found_in_data: HashSet<&str> = passes
        .iter()
        .flat_map(|(_, p)| p.found.iter().map(String::as_str))
        .collect();
    // Delete manifests are read for the duplicate check, to name a delete file passed as data,
    // and where pruning could remove an entry.
    let unfound = plan
        .to_delete
        .iter()
        .any(|p| !found_in_data.contains(p.as_str()));
    let read_deletes = |_: &ManifestFile| check_added || unfound;
    // Added data files have a higher sequence number than any delete file of the base.
    passes.extend(
        pass_all(
            producer,
            &plan,
            deletes,
            &read_deletes,
            min_live_sequence,
            &shared,
        )
        .await?,
    );

    let duplicates: Vec<&str> = passes
        .iter()
        .flat_map(|(_, p)| p.duplicates.iter().map(String::as_str))
        .collect();
    if !duplicates.is_empty() {
        return Err(invalid(format!(
            "Cannot add files that are already referenced by table, files: {}",
            duplicates.join(", ")
        )));
    }
    let named_as_data: Vec<&str> = passes
        .iter()
        .flat_map(|(_, p)| p.named_as_data.iter().map(String::as_str))
        .collect();
    if !named_as_data.is_empty() {
        return Err(invalid(format!(
            "Only data files can be deleted; these are delete files: {}",
            named_as_data.join(", ")
        )));
    }
    let found: HashSet<&str> = passes
        .iter()
        .flat_map(|(_, p)| p.found.iter().map(String::as_str))
        .collect();
    let mut missing: Vec<&str> = plan
        .to_delete
        .iter()
        .map(String::as_str)
        .filter(|p| !found.contains(p))
        .collect();
    if !missing.is_empty() {
        missing.sort();
        return Err(invalid(format!(
            "Cannot delete files that are not live in the base snapshot: {}",
            missing.join(", ")
        )));
    }

    passes.sort_by_key(|(i, _)| *i);
    let mut manifests: Vec<ManifestFile> =
        passes.into_iter().filter_map(|(_, p)| p.manifest).collect();
    *collector = shared
        .into_inner()
        .map_err(|_| Error::new(ErrorKind::Unexpected, "Summary collector poisoned"))?;

    if !plan.added_data_files.is_empty() {
        let spec = metadata.default_partition_spec().as_ref().clone();
        let schema = metadata.current_schema().clone();
        manifests.push(
            producer
                .added_files_writer(
                    plan.added_data_files,
                    ManifestContentType::Data,
                    spec,
                    schema,
                )?
                .write_manifest_file()
                .await?,
        );
    }
    let mut by_spec: HashMap<i32, Vec<DataFile>> = HashMap::new();
    for file in plan.added_delete_files {
        by_spec
            .entry(file.partition_spec_id)
            .or_default()
            .push(file);
    }
    let mut spec_ids: Vec<i32> = by_spec.keys().copied().collect();
    spec_ids.sort();
    for spec_id in spec_ids {
        let (spec, schema, _) = bound_spec(metadata, spec_id)?;
        let files = by_spec.remove(&spec_id).unwrap_or_default();
        let spec_ref = Arc::new(spec.clone());
        for file in &files {
            collector.add_file(file, schema.clone(), spec_ref.clone());
        }
        manifests.push(
            producer
                .added_files_writer(files, ManifestContentType::Deletes, spec, schema)?
                .write_manifest_file()
                .await?,
        );
    }
    Ok(manifests)
}

#[cfg(test)]
mod tests {
    use super::{SummaryValues, decode_summaries, may_hold};
    use crate::spec::{
        Datum, FieldSummary, Literal, NestedField, PrimitiveType, Struct, StructType, Type,
    };

    #[test]
    fn test_summary_with_one_bound_may_hold_any_value() {
        let ty = StructType::new(vec![
            NestedField::optional(1000, "p", Type::Primitive(PrimitiveType::Long)).into(),
        ]);
        let bound = Datum::long(5).to_bytes().unwrap();
        let one_bound = FieldSummary {
            lower_bound: Some(bound.clone()),
            ..FieldSummary::default()
        };
        let no_bound = FieldSummary::default();
        let both = FieldSummary {
            lower_bound: Some(bound.clone()),
            upper_bound: Some(bound),
            ..FieldSummary::default()
        };
        let one = Struct::from_iter([Some(Literal::long(1))]);

        let decoded = |s: FieldSummary| decode_summaries(Some(&[s]), &ty).unwrap();
        assert!(matches!(
            decoded(one_bound.clone())[0].1,
            SummaryValues::Unknown
        ));
        assert!(may_hold(Some(&decoded(one_bound)), &one, &ty));
        assert!(!may_hold(Some(&decoded(no_bound)), &one, &ty));
        assert!(!may_hold(Some(&decoded(both)), &one, &ty));
    }
}
