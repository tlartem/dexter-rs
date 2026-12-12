//! Bounded, data-only inspection of the published F32 safetensors checkpoint.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Error, Result, require};

const MAX_HEADER_BYTES: u64 = 1_048_576;
const MAX_TENSORS: usize = 2048;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorDescriptor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

// Deserialize directly to typed descriptors: JSON Value/maps silently discard
// duplicate keys, which could give our validator and native MLX different views.
struct UniqueHeader(BTreeMap<String, TensorDescriptor>);

impl<'de> Deserialize<'de> for UniqueHeader {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct HeaderVisitor;
        impl<'de> serde::de::Visitor<'de> for HeaderVisitor {
            type Value = UniqueHeader;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a safetensors header with unique tensor names")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                use serde::de::Error as _;
                let mut tensors = BTreeMap::new();
                let mut metadata_seen = false;
                while let Some(name) = access.next_key::<String>()? {
                    if name == "__metadata__" {
                        if metadata_seen {
                            return Err(A::Error::custom("duplicate metadata key"));
                        }
                        metadata_seen = true;
                        let _: BTreeMap<String, String> = access.next_value()?;
                    } else {
                        if tensors.contains_key(&name) {
                            return Err(A::Error::custom("duplicate tensor name"));
                        }
                        if tensors.len() >= MAX_TENSORS {
                            return Err(A::Error::custom("too many tensors"));
                        }
                        tensors.insert(name, access.next_value::<TensorDescriptor>()?);
                    }
                }
                Ok(UniqueHeader(tensors))
            }
        }
        deserializer.deserialize_map(HeaderVisitor)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct CheckpointIndex {
    pub file_bytes: u64,
    pub header_bytes: u64,
    pub parameters: u64,
    pub tensors: BTreeMap<String, TensorDescriptor>,
}

impl CheckpointIndex {
    pub fn open(path: &Path) -> Result<Self> {
        Self::read(&mut File::open(path)?)
    }

    pub fn read(reader: &mut (impl Read + Seek)) -> Result<Self> {
        let file_bytes = reader.seek(SeekFrom::End(0))?;
        reader.rewind()?;
        let mut length = [0; 8];
        reader.read_exact(&mut length)?;
        let header_bytes = u64::from_le_bytes(length);
        require(
            (2..=MAX_HEADER_BYTES).contains(&header_bytes),
            "invalid safetensors header size",
        )?;
        let payload_start = 8 + header_bytes;
        require(payload_start <= file_bytes, "truncated safetensors header")?;
        let mut bytes = vec![0; header_bytes as usize];
        reader.read_exact(&mut bytes)?;
        // Bound both parsing work and allocations before touching tensor data.
        let UniqueHeader(map) = serde_json::from_slice(&bytes)?;
        require(
            !map.is_empty() && map.len() <= MAX_TENSORS,
            "invalid tensor count",
        )?;
        let mut tensors = BTreeMap::new();
        let mut parameters = 0u64;
        for (name, descriptor) in map {
            require(!name.is_empty() && name.len() <= 512, "invalid tensor name")?;
            require(
                descriptor.dtype == "F32",
                format!("unsupported dtype for {name}: only published F32 weights are accepted"),
            )?;
            require(
                descriptor.shape.len() <= 8,
                format!("too many dimensions: {name}"),
            )?;
            let count = descriptor.shape.iter().try_fold(1u64, |count, &dim| {
                require(dim > 0, "zero-sized tensor dimension")?;
                count
                    .checked_mul(dim as u64)
                    .ok_or_else(|| Error::Invalid("tensor dimensions overflow".into()))
            })?;
            let tensor_bytes = count
                .checked_mul(4)
                .ok_or_else(|| Error::Invalid("tensor size overflows".into()))?;
            let [start, end] = descriptor.data_offsets;
            require(
                end.checked_sub(start) == Some(tensor_bytes),
                format!("tensor shape/offset mismatch: {name}"),
            )?;
            require(
                end <= file_bytes - payload_start,
                format!("tensor exceeds file: {name}"),
            )?;
            parameters = parameters
                .checked_add(count)
                .ok_or_else(|| Error::Invalid("parameter count overflows".into()))?;
            tensors.insert(name, descriptor);
        }
        let mut ranges: Vec<_> = tensors.values().map(|t| t.data_offsets).collect();
        ranges.sort_unstable();
        let mut next = 0;
        for [start, end] in ranges {
            require(start == next, "tensor ranges overlap or contain gaps")?;
            next = end;
        }
        require(
            next == file_bytes - payload_start,
            "unreferenced data or truncated checkpoint",
        )?;
        Ok(Self {
            file_bytes,
            header_bytes,
            parameters,
            tensors,
        })
    }
}

/// Stream the full file instead of allocating several GB for checksum verification.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1_048_576];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn file(header: serde_json::Value, payload: &[u8]) -> Cursor<Vec<u8>> {
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(payload);
        Cursor::new(bytes)
    }

    #[test]
    fn inspects_without_interpreting_tensor_data() {
        let mut file = file(
            serde_json::json!({"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}),
            &[0; 8],
        );
        let index = CheckpointIndex::read(&mut file).unwrap();
        assert_eq!(index.parameters, 2);
        assert_eq!(index.tensors.len(), 1);
    }

    #[test]
    fn rejects_duplicate_tensor_names_and_descriptor_fields() {
        for header in [
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            r#"{"a":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        ] {
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header.as_bytes());
            bytes.extend([0; 4]);
            assert!(CheckpointIndex::read(&mut Cursor::new(bytes)).is_err());
        }
    }

    #[test]
    fn refuses_huge_header_before_allocation() {
        assert!(CheckpointIndex::read(&mut Cursor::new(u64::MAX.to_le_bytes())).is_err());
    }

    #[test]
    fn refuses_overlaps_wrong_shapes_trailing_bytes_and_other_formats() {
        for header in [
            serde_json::json!({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}),
            serde_json::json!({"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}),
            serde_json::json!({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}),
            serde_json::json!({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}),
            serde_json::json!({"a":{"dtype":"F32","shape":[usize::MAX,usize::MAX],"data_offsets":[0,8]}}),
        ] {
            assert!(CheckpointIndex::read(&mut file(header, &[0; 8])).is_err());
        }
        assert!(CheckpointIndex::read(&mut Cursor::new(b"not a pickle or a tensor file")).is_err());
    }
}
