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

//! Struct type for Iceberg values

use std::borrow::Borrow;
use std::hash::{Hash, Hasher};
use std::ops::Index;

use super::{Literal, PrimitiveLiteral};

/// The partition struct stores the tuple of partition values for each file.
/// Its type is derived from the partition fields of the partition spec used to write the manifest file.
/// In v2, the partition struct's field ids must match the ids from the partition spec.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Struct {
    /// Vector to store the field values
    fields: Vec<Option<Literal>>,
}

impl Struct {
    /// Create a empty struct.
    pub fn empty() -> Self {
        Self { fields: Vec::new() }
    }

    /// Create a iterator to read the field in order of field_value.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Option<&Literal>> {
        self.fields.iter().map(|field| field.as_ref())
    }

    /// returns true if the field at position `index` is null
    pub fn is_null_at_index(&self, index: usize) -> bool {
        self.fields[index].is_none()
    }

    /// Return fields in the struct.
    pub fn fields(&self) -> &[Option<Literal>] {
        &self.fields
    }
}

impl Index<usize> for Struct {
    type Output = Option<Literal>;

    fn index(&self, idx: usize) -> &Self::Output {
        &self.fields[idx]
    }
}

impl IntoIterator for Struct {
    type Item = Option<Literal>;

    type IntoIter = std::vec::IntoIter<Option<Literal>>;

    fn into_iter(self) -> Self::IntoIter {
        self.fields.into_iter()
    }
}

impl FromIterator<Option<Literal>> for Struct {
    fn from_iter<I: IntoIterator<Item = Option<Literal>>>(iter: I) -> Self {
        Struct {
            fields: iter.into_iter().collect(),
        }
    }
}

/// A partition as writers group rows by: unlike `Struct` equality, -0.0 and 0.0 differ, as in Java.
#[derive(Debug, Clone)]
pub(crate) struct PartitionGroupKey(Struct);

impl PartitionGroupKey {
    pub(crate) fn new(partition: Struct) -> Self {
        Self(partition)
    }

    pub(crate) fn partition(&self) -> &Struct {
        &self.0
    }

    pub(crate) fn into_partition(self) -> Struct {
        self.0
    }

    /// Whether `partition` falls in this group.
    pub(crate) fn holds(&self, partition: &Struct) -> bool {
        same_group(&self.0, partition)
    }
}

/// A partition probed against `PartitionGroupKey`s without building one.
pub(crate) trait AsPartitionGroupKey {
    fn group_partition(&self) -> &Struct;
}

impl AsPartitionGroupKey for Struct {
    fn group_partition(&self) -> &Struct {
        self
    }
}

impl AsPartitionGroupKey for PartitionGroupKey {
    fn group_partition(&self) -> &Struct {
        &self.0
    }
}

// Map lookups by `&Struct` rely on the dyn form hashing and comparing like the owned key.
impl<'a> Borrow<dyn AsPartitionGroupKey + 'a> for PartitionGroupKey {
    fn borrow(&self) -> &(dyn AsPartitionGroupKey + 'a) {
        self
    }
}

fn negative_zeros(partition: &Struct) -> impl Iterator<Item = bool> + '_ {
    partition.iter().map(|value| match value {
        Some(Literal::Primitive(PrimitiveLiteral::Float(v))) => {
            v.0 == 0.0 && v.0.is_sign_negative()
        }
        Some(Literal::Primitive(PrimitiveLiteral::Double(v))) => {
            v.0 == 0.0 && v.0.is_sign_negative()
        }
        _ => false,
    })
}

fn same_group(a: &Struct, b: &Struct) -> bool {
    a == b && negative_zeros(a).eq(negative_zeros(b))
}

fn hash_group<H: Hasher>(partition: &Struct, state: &mut H) {
    partition.hash(state);
    negative_zeros(partition).for_each(|negative| negative.hash(state));
}

impl PartialEq for dyn AsPartitionGroupKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        same_group(self.group_partition(), other.group_partition())
    }
}

impl Eq for dyn AsPartitionGroupKey + '_ {}

impl Hash for dyn AsPartitionGroupKey + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_group(self.group_partition(), state);
    }
}

impl PartialEq for PartitionGroupKey {
    fn eq(&self, other: &Self) -> bool {
        same_group(&self.0, &other.0)
    }
}

impl Eq for PartitionGroupKey {}

impl Hash for PartitionGroupKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_group(&self.0, state);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;

    fn key(value: Literal) -> PartitionGroupKey {
        PartitionGroupKey::new(Struct::from_iter([Some(value)]))
    }

    #[test]
    fn test_group_key_keeps_zero_signs_apart_and_nans_together() {
        assert_ne!(key(Literal::double(-0.0)), key(Literal::double(0.0)));
        assert_ne!(key(Literal::float(-0.0_f32)), key(Literal::float(0.0_f32)));
        assert_eq!(key(Literal::double(0.0)), key(Literal::double(0.0)));
        assert_eq!(key(Literal::double(-0.0)), key(Literal::double(-0.0)));
        assert_eq!(
            key(Literal::double(f64::NAN)),
            key(Literal::double(-f64::NAN))
        );
        assert_eq!(
            key(Literal::float(f32::NAN)),
            key(Literal::float(f32::from_bits(0x7fc0_0001)))
        );
        assert_ne!(key(Literal::double(1.0)), key(Literal::double(2.0)));
        assert_eq!(key(Literal::string("a")), key(Literal::string("a")));

        let set: HashSet<_> = [-0.0, 0.0, -0.0, f64::NAN, -f64::NAN]
            .into_iter()
            .map(|v| key(Literal::double(v)))
            .collect();
        assert_eq!(set.len(), 3);

        // A borrowed `Struct` finds the key of its own zero sign only.
        let map = HashMap::from([(key(Literal::double(-0.0)), 1)]);
        let probe = |v: f64| {
            let partition = Struct::from_iter([Some(Literal::double(v))]);
            map.get(&partition as &dyn AsPartitionGroupKey).copied()
        };
        assert_eq!(probe(-0.0), Some(1));
        assert_eq!(probe(0.0), None);
    }
}
