use md5::{Digest, Md5};

use crate::{API_VERSION, MAX_STR_LEN, MD5_HASH_LEN};

/// Defines [`BlockID`] and its conversions from a single list of IDs, so that they cannot disagree.
macro_rules! block_ids {
    (
        $(#[$enum_attr:meta])*
        pub enum BlockID {
            $($(#[$attr:meta])* $name:ident = $raw:literal,)*
        }
    ) => {
        $(#[$enum_attr])*
        pub enum BlockID {
            $(
                $(#[$attr])*
                #[doc = concat!("Block ID `", stringify!($raw), "`")]
                $name,
            )*
            /// A block ID that this library does not know, such as a custom data block.
            Other(u64),
        }

        impl BlockID {
            /// Convert a raw ID (e.g. read from file) into one of our variants.
            /// IDs without a variant of their own become [`BlockID::Other`].
            pub const fn from_u64(raw: u64) -> Self {
                match raw {
                    $($raw => Self::$name,)*
                    _ => Self::Other(raw),
                }
            }

            /// The raw ID, as stored in the file.
            pub const fn to_u64(self) -> u64 {
                match self {
                    $(Self::$name => $raw,)*
                    Self::Other(raw) => raw,
                }
            }
        }
    };
}

block_ids! {
    /// Block IDs of the standard blocks
    #[derive(Default, Debug, PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
    pub enum BlockID {
        // === Standard non-trajectory blocks ===
        #[default]
        GeneralInfo = 0x0000_0000_0000_0000,
        Molecules = 0x0000_0000_0000_0001,
        TrajectoryFrameSet = 0x0000_0000_0000_0002,
        ParticleMapping = 0x0000_0000_0000_0003,

        // === Standard trajectory blocks ===
        TrajBoxShape = 0x0000_0000_1000_0000,
        TrajPositions = 0x0000_0000_1000_0001,
        TrajVelocities = 0x0000_0000_1000_0002,
        TrajForces = 0x0000_0000_1000_0003,
        TrajPartialCharges = 0x0000_0000_1000_0004,
        TrajFormalCharges = 0x0000_0000_1000_0005,
        TrajBFactors = 0x0000_0000_1000_0006,
        TrajAnisotropicBFactors = 0x0000_0000_1000_0007,
        TrajOccupancy = 0x0000_0000_1000_0008,
        TrajGeneralComments = 0x0000_0000_1000_0009,
        TrajMasses = 0x0000_0000_1000_0010,

        // === GROMACS-specific blocks ===
        GmxLambda = 0x1000_0000_1000_0000,
        GmxEnergyAngle = 0x1000_0000_1000_0001,
        GmxEnergyRyckaertBell = 0x1000_0000_1000_0002,
        GmxEnergyLj14 = 0x1000_0000_1000_0003,
        GmxEnergyCoulomb14 = 0x1000_0000_1000_0004,
        GmxEnergyLjSr = 0x1000_0000_1000_0005,
        GmxEnergyCoulombSr = 0x1000_0000_1000_0006,
        GmxEnergyCoulRecip = 0x1000_0000_1000_0007,
        GmxEnergyPotential = 0x1000_0000_1000_0008,
        GmxEnergyKineticEn = 0x1000_0000_1000_0009,
        GmxEnergyTotalEnergy = 0x1000_0000_1000_0010,
        GmxEnergyTemperature = 0x1000_0000_1000_0011,
        GmxEnergyPressure = 0x1000_0000_1000_0012,
        GmxEnergyConstrRmsd = 0x1000_0000_1000_0013,
        GmxEnergyConstr2Rmsd = 0x1000_0000_1000_0014,
        GmxEnergyBoxX = 0x1000_0000_1000_0015,
        GmxEnergyBoxY = 0x1000_0000_1000_0016,
        GmxEnergyBoxZ = 0x1000_0000_1000_0017,
        GmxEnergyBoxxx = 0x1000_0000_1000_0018,
        GmxEnergyBoxyy = 0x1000_0000_1000_0019,
        GmxEnergyBoxzz = 0x1000_0000_1000_0020,
        GmxEnergyBoxyx = 0x1000_0000_1000_0021,
        GmxEnergyBoxzx = 0x1000_0000_1000_0022,
        GmxEnergyBoxzy = 0x1000_0000_1000_0023,
        GmxEnergyBoxvelxx = 0x1000_0000_1000_0024,
        GmxEnergyBoxvelyy = 0x1000_0000_1000_0025,
        GmxEnergyBoxvelzz = 0x1000_0000_1000_0026,
        GmxEnergyBoxvelyx = 0x1000_0000_1000_0027,
        GmxEnergyBoxvelzx = 0x1000_0000_1000_0028,
        GmxEnergyBoxvelzy = 0x1000_0000_1000_0029,
        GmxEnergyVolume = 0x1000_0000_1000_0030,
        GmxEnergyDensity = 0x1000_0000_1000_0031,
        GmxEnergyPv = 0x1000_0000_1000_0032,
        GmxEnergyEnthalpy = 0x1000_0000_1000_0033,
        GmxEnergyVirXx = 0x1000_0000_1000_0034,
        GmxEnergyVirXy = 0x1000_0000_1000_0035,
        GmxEnergyVirXz = 0x1000_0000_1000_0036,
        GmxEnergyVirYx = 0x1000_0000_1000_0037,
        GmxEnergyVirYy = 0x1000_0000_1000_0038,
        GmxEnergyVirYz = 0x1000_0000_1000_0039,
        GmxEnergyVirZx = 0x1000_0000_1000_0040,
        GmxEnergyVirZy = 0x1000_0000_1000_0041,
        GmxEnergyVirZz = 0x1000_0000_1000_0042,
        GmxEnergyShakevirXx = 0x1000_0000_1000_0043,
        GmxEnergyShakevirXy = 0x1000_0000_1000_0044,
        GmxEnergyShakevirXz = 0x1000_0000_1000_0045,
        GmxEnergyShakevirYx = 0x1000_0000_1000_0046,
        GmxEnergyShakevirYy = 0x1000_0000_1000_0047,
        GmxEnergyShakevirYz = 0x1000_0000_1000_0048,
        GmxEnergyShakevirZx = 0x1000_0000_1000_0049,
        GmxEnergyShakevirZy = 0x1000_0000_1000_0050,
        GmxEnergyShakevirZz = 0x1000_0000_1000_0051,
        GmxEnergyForcevirXx = 0x1000_0000_1000_0052,
        GmxEnergyForcevirXy = 0x1000_0000_1000_0053,
        GmxEnergyForcevirXz = 0x1000_0000_1000_0054,
        GmxEnergyForcevirYx = 0x1000_0000_1000_0055,
        GmxEnergyForcevirYy = 0x1000_0000_1000_0056,
        GmxEnergyForcevirYz = 0x1000_0000_1000_0057,
        GmxEnergyForcevirZx = 0x1000_0000_1000_0058,
        GmxEnergyForcevirZy = 0x1000_0000_1000_0059,
        GmxEnergyForcevirZz = 0x1000_0000_1000_0060,
        GmxEnergyPresXx = 0x1000_0000_1000_0061,
        GmxEnergyPresXy = 0x1000_0000_1000_0062,
        GmxEnergyPresXz = 0x1000_0000_1000_0063,
        GmxEnergyPresYx = 0x1000_0000_1000_0064,
        GmxEnergyPresYy = 0x1000_0000_1000_0065,
        GmxEnergyPresYz = 0x1000_0000_1000_0066,
        GmxEnergyPresZx = 0x1000_0000_1000_0067,
        GmxEnergyPresZy = 0x1000_0000_1000_0068,
        GmxEnergyPresZz = 0x1000_0000_1000_0069,
        GmxEnergySurfxsurften = 0x1000_0000_1000_0070,
        GmxEnergyMux = 0x1000_0000_1000_0071,
        GmxEnergyMuy = 0x1000_0000_1000_0072,
        GmxEnergyMuz = 0x1000_0000_1000_0073,
        GmxEnergyVcos = 0x1000_0000_1000_0074,
        GmxEnergyVisc = 0x1000_0000_1000_0075,
        GmxEnergyBarostat = 0x1000_0000_1000_0076,
        GmxEnergyTSystem = 0x1000_0000_1000_0077,
        GmxEnergyLambSystem = 0x1000_0000_1000_0078,
        GmxSelectionGroupNames = 0x1000_0000_1000_0079,
        GmxAtomSelectionGroup = 0x1000_0000_1000_0080,
    }
}

impl BlockID {
    /// Whether the contents of the block are read as a data block.
    ///
    /// Like C, this compares the IDs as signed integers.
    pub(crate) const fn is_data_block(self) -> bool {
        self.to_u64().cast_signed() >= Self::TrajBoxShape.to_u64().cast_signed()
    }
}

#[derive(Debug, Default)]
pub struct GenBlock {
    /// The size of the block header in bytes
    pub header_contents_size: u64,

    /// The size of the block contents in bytes
    pub block_contents_size: u64,

    /// The ID of the block to determine its type
    pub(crate) id: BlockID,

    /// The MD5 hash of the block to verify integrity
    /// (fixed‐length array of exactly `MD5_HASH_LEN` bytes)
    pub md5_hash: [u8; MD5_HASH_LEN],

    /// The name of the block
    /// We wrap it as `Option<String>` so that `None` corresponds to a NULL pointer.
    pub name: Option<String>,

    /// The library version used to write the block
    pub version: u64,
    pub alt_hash_type: i64,
    pub alt_hash_len: i64,
    /// Alternative hash bytes (could be binary; `None` means NULL in C)
    pub alt_hash: Option<Vec<u8>>,

    /// Signature metadata
    pub signature_type: i64,
    pub signature_len: i64,
    /// Signature bytes (could be binary; `None` means NULL in C)
    pub signature: Option<Vec<u8>>,

    /// The full block header contents (arbitrary bytes; `None` ⇔ NULL pointer)
    pub header_contents: Option<Vec<u8>>,

    /// The full block contents (arbitrary bytes; `None` ⇔ NULL pointer)
    pub block_contents: Option<Vec<u8>>,
}

impl GenBlock {
    // c function name: tng_block_init
    pub fn new() -> Self {
        Self {
            id: BlockID::GeneralInfo,
            version: API_VERSION,
            ..Default::default()
        }
    }

    /// C API: `tng_block_md5_hash_generate`
    ///
    /// Generate the MD5 hash of a block. The hash is created based on
    /// the actual block contents
    pub(crate) fn md5_hash_generate(&mut self) {
        let mut hasher = Md5::new();
        hasher.update(
            self.block_contents
                .as_ref()
                .expect("block must have Some contents")
                .as_slice(),
        );
        self.md5_hash.copy_from_slice(&hasher.finalize());
    }

    // C API: `block_header_len_calculate`
    /// Calculates the size (in bytes) of the block header, including
    /// fixed fields and the bounded name string length.
    ///
    /// If the block name is `None`, it will be treated as an empty string.
    ///
    /// Returns the total header size in bytes.
    pub(crate) fn calculate_header_len(&self) -> u64 {
        // Ensure we have at least an empty string
        let name = self.name.as_deref().unwrap_or("");
        let name_len = std::cmp::min(name.len() + 1, MAX_STR_LEN); // +1 for null-terminator

        let length = size_of::<u64>()  // header_contents_size
        + size_of::<u64>()  // block_contents_size
        + size_of::<u64>() // id
        + size_of::<u64>()   // block_version
        + MD5_HASH_LEN             // checksum
        + name_len; // name (null-terminated and bounded)
        u64::try_from(length).expect("u64 from usize")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_id_round_trips_through_its_raw_value() {
        assert_eq!(BlockID::from_u64(0x1000_0001), BlockID::TrajPositions);
        assert_eq!(BlockID::TrajPositions.to_u64(), 0x1000_0001);

        for raw in [0x42, 0x1000_0000_2000_0042, u64::MAX] {
            assert_eq!(BlockID::from_u64(raw), BlockID::Other(raw));
            assert_eq!(BlockID::Other(raw).to_u64(), raw);
        }
    }

    #[test]
    fn only_ids_from_box_shape_upwards_are_data_blocks() {
        assert!(BlockID::TrajBoxShape.is_data_block());
        assert!(BlockID::GmxLambda.is_data_block());
        assert!(BlockID::Other(0x1000_0000_2000_0042).is_data_block());
        assert!(!BlockID::ParticleMapping.is_data_block());
        assert!(!BlockID::Other(0x42).is_data_block());
        // Negative as the signed integer that C uses.
        assert!(!BlockID::Other(u64::MAX).is_data_block());
    }
}
