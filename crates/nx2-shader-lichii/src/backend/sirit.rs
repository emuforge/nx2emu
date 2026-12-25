//! Safe Rust SPIR-V module builder modeled 1:1 after Sirit.

use std::collections::{BTreeSet, HashMap};

/// SPIR-V magic number (`0x07230203`).
pub const SPIRV_MAGIC_NUMBER: u32 = 0x0723_0203;

/// Generator magic number emitted in the SPIR-V header (matches Sirit).
pub const GENERATOR_MAGIC_NUMBER: u32 = 0;

/// Default SPIR-V version (`1.6`).
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

/// A SPIR-V SSA identifier. Zero represents an unset/invalid ID.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Id {
    /// Raw SPIR-V result ID (`0` = invalid).
    pub value: u32,
}

impl Id {
    /// Invalid/empty SPIR-V ID (`0`).
    pub const INVALID: Self = Self { value: 0 };

    /// Creates a new `Id` from a raw SPIR-V word.
    #[inline]
    pub const fn new(value: u32) -> Self {
        Self { value }
    }

    /// Returns `true` if the ID is non-zero.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.value != 0
    }
}

/// Returns `true` if `id` is valid (non-zero).
#[inline]
pub const fn valid_id(id: Id) -> bool {
    id.value != 0
}

/// Scalar literal operand accepted by SPIR-V instructions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Literal {
    /// 32-bit unsigned integer literal.
    U32(u32),
    /// 32-bit signed integer literal.
    I32(i32),
    /// 64-bit unsigned integer literal.
    U64(u64),
    /// 64-bit signed integer literal.
    I64(i64),
    /// 32-bit IEEE 754 float literal.
    F32(f32),
    /// 64-bit IEEE 754 float literal.
    F64(f64),
}

impl From<u16> for Literal {
    #[inline]
    fn from(v: u16) -> Self {
        Self::U32(u32::from(v))
    }
}

impl From<u32> for Literal {
    #[inline]
    fn from(v: u32) -> Self {
        Self::U32(v)
    }
}

impl From<i32> for Literal {
    #[inline]
    fn from(v: i32) -> Self {
        Self::I32(v)
    }
}

impl From<u64> for Literal {
    #[inline]
    fn from(v: u64) -> Self {
        Self::U64(v)
    }
}

impl From<i64> for Literal {
    #[inline]
    fn from(v: i64) -> Self {
        Self::I64(v)
    }
}

impl From<f32> for Literal {
    #[inline]
    fn from(v: f32) -> Self {
        Self::F32(v)
    }
}

impl From<f64> for Literal {
    #[inline]
    fn from(v: f64) -> Self {
        Self::F64(v)
    }
}

/// SPIR-V instruction opcodes and operand enumerations.
#[allow(missing_docs)]
pub mod spv {
    /// SPIR-V instruction opcodes (from Khronos `spirv.core.grammar.json`).
    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum Op {
        Nop = 0,
        Undef = 1,
        Name = 5,
        MemberName = 6,
        String = 7,
        Line = 8,
        Extension = 10,
        ExtInstImport = 11,
        ExtInst = 12,
        MemoryModel = 14,
        EntryPoint = 15,
        ExecutionMode = 16,
        Capability = 17,
        TypeVoid = 19,
        TypeBool = 20,
        TypeInt = 21,
        TypeFloat = 22,
        TypeVector = 23,
        TypeMatrix = 24,
        TypeImage = 25,
        TypeSampler = 26,
        TypeSampledImage = 27,
        TypeArray = 28,
        TypeRuntimeArray = 29,
        TypeStruct = 30,
        TypeOpaque = 31,
        TypePointer = 32,
        TypeFunction = 33,
        ConstantTrue = 41,
        ConstantFalse = 42,
        Constant = 43,
        ConstantComposite = 44,
        ConstantSampler = 45,
        ConstantNull = 46,
        Function = 54,
        FunctionParameter = 55,
        FunctionEnd = 56,
        FunctionCall = 57,
        Variable = 59,
        ImageTexelPointer = 60,
        Load = 61,
        Store = 62,
        AccessChain = 65,
        Decorate = 71,
        MemberDecorate = 72,
        VectorExtractDynamic = 77,
        VectorInsertDynamic = 78,
        VectorShuffle = 79,
        CompositeConstruct = 80,
        CompositeExtract = 81,
        CompositeInsert = 82,
        SampledImage = 86,
        ImageSampleImplicitLod = 87,
        ImageSampleExplicitLod = 88,
        ImageSampleDrefImplicitLod = 89,
        ImageSampleDrefExplicitLod = 90,
        ImageSampleProjImplicitLod = 91,
        ImageSampleProjExplicitLod = 92,
        ImageSampleProjDrefImplicitLod = 93,
        ImageSampleProjDrefExplicitLod = 94,
        ImageFetch = 95,
        ImageGather = 96,
        ImageDrefGather = 97,
        ImageRead = 98,
        ImageWrite = 99,
        Image = 100,
        ImageQuerySizeLod = 103,
        ImageQuerySize = 104,
        ImageQueryLod = 105,
        ImageQueryLevels = 106,
        ImageQuerySamples = 107,
        ConvertFToU = 109,
        ConvertFToS = 110,
        ConvertSToF = 111,
        ConvertUToF = 112,
        UConvert = 113,
        SConvert = 114,
        FConvert = 115,
        QuantizeToF16 = 116,
        ConvertPtrToU = 117,
        ConvertUToPtr = 120,
        Bitcast = 124,
        SNegate = 126,
        FNegate = 127,
        IAdd = 128,
        FAdd = 129,
        ISub = 130,
        FSub = 131,
        IMul = 132,
        FMul = 133,
        UDiv = 134,
        SDiv = 135,
        FDiv = 136,
        UMod = 137,
        SRem = 138,
        SMod = 139,
        FRem = 140,
        FMod = 141,
        VectorTimesScalar = 142,
        Dot = 148,
        IAddCarry = 149,
        UMulExtended = 151,
        SMulExtended = 152,
        Any = 154,
        All = 155,
        IsNan = 156,
        IsInf = 157,
        LogicalEqual = 164,
        LogicalNotEqual = 165,
        LogicalOr = 166,
        LogicalAnd = 167,
        LogicalNot = 168,
        Select = 169,
        IEqual = 170,
        INotEqual = 171,
        UGreaterThan = 172,
        SGreaterThan = 173,
        UGreaterThanEqual = 174,
        SGreaterThanEqual = 175,
        ULessThan = 176,
        SLessThan = 177,
        ULessThanEqual = 178,
        SLessThanEqual = 179,
        FOrdEqual = 180,
        FUnordEqual = 181,
        FOrdNotEqual = 182,
        FUnordNotEqual = 183,
        FOrdLessThan = 184,
        FUnordLessThan = 185,
        FOrdGreaterThan = 186,
        FUnordGreaterThan = 187,
        FOrdLessThanEqual = 188,
        FUnordLessThanEqual = 189,
        FOrdGreaterThanEqual = 190,
        FUnordGreaterThanEqual = 191,
        ShiftRightLogical = 194,
        ShiftRightArithmetic = 195,
        ShiftLeftLogical = 196,
        BitwiseOr = 197,
        BitwiseXor = 198,
        BitwiseAnd = 199,
        Not = 200,
        BitFieldInsert = 201,
        BitFieldSExtract = 202,
        BitFieldUExtract = 203,
        BitReverse = 204,
        BitCount = 205,
        DPdx = 207,
        DPdy = 208,
        Fwidth = 209,
        DPdxFine = 210,
        DPdyFine = 211,
        FwidthFine = 212,
        DPdxCoarse = 213,
        DPdyCoarse = 214,
        FwidthCoarse = 215,
        EmitVertex = 218,
        EndPrimitive = 219,
        EmitStreamVertex = 220,
        EndStreamPrimitive = 221,
        ControlBarrier = 224,
        MemoryBarrier = 225,
        AtomicLoad = 227,
        AtomicStore = 228,
        AtomicExchange = 229,
        AtomicCompareExchange = 230,
        AtomicIIncrement = 232,
        AtomicIDecrement = 233,
        AtomicIAdd = 234,
        AtomicISub = 235,
        AtomicSMin = 236,
        AtomicUMin = 237,
        AtomicSMax = 238,
        AtomicUMax = 239,
        AtomicAnd = 240,
        AtomicOr = 241,
        AtomicXor = 242,
        Phi = 245,
        LoopMerge = 246,
        SelectionMerge = 247,
        Label = 248,
        Branch = 249,
        BranchConditional = 250,
        Switch = 251,
        Kill = 252,
        Return = 253,
        ReturnValue = 254,
        Unreachable = 255,
        ImageSparseSampleImplicitLod = 305,
        ImageSparseSampleExplicitLod = 306,
        ImageSparseSampleDrefImplicitLod = 307,
        ImageSparseSampleDrefExplicitLod = 308,
        ImageSparseFetch = 313,
        ImageSparseGather = 314,
        ImageSparseDrefGather = 315,
        ImageSparseTexelsResident = 316,
        ImageSparseRead = 320,
        GroupNonUniformAll = 334,
        GroupNonUniformAny = 335,
        GroupNonUniformAllEqual = 336,
        GroupNonUniformBroadcast = 337,
        GroupNonUniformBroadcastFirst = 338,
        GroupNonUniformBallot = 339,
        GroupNonUniformBallotFindLSB = 343,
        GroupNonUniformShuffle = 345,
        GroupNonUniformShuffleXor = 346,
        GroupNonUniformShuffleUp = 347,
        GroupNonUniformShuffleDown = 348,
        GroupNonUniformQuadBroadcast = 365,
        GroupNonUniformQuadSwap = 366,
        TerminateInvocation = 4416,
        SubgroupBallotKHR = 4421,
        SubgroupAllKHR = 4428,
        SubgroupAnyKHR = 4429,
        SubgroupAllEqualKHR = 4430,
        SubgroupReadInvocationKHR = 4432,
        TypeCooperativeMatrixKHR = 4456,
        CooperativeMatrixLoadKHR = 4457,
        CooperativeMatrixStoreKHR = 4458,
        CooperativeMatrixMulAddKHR = 4459,
        EmitMeshTasksEXT = 5294,
        SetMeshOutputsEXT = 5295,
        DemoteToHelperInvocation = 5380,
        AtomicFMinEXT = 5614,
        AtomicFMaxEXT = 5615,
    }

    /// GLSL.std.450 extended instruction opcodes.
    pub mod glsl450 {
        pub const ROUND: u32 = 1;
        pub const ROUND_EVEN: u32 = 2;
        pub const TRUNC: u32 = 3;
        pub const FABS: u32 = 4;
        pub const SABS: u32 = 5;
        pub const FSIGN: u32 = 6;
        pub const SSIGN: u32 = 7;
        pub const FLOOR: u32 = 8;
        pub const CEIL: u32 = 9;
        pub const FRACT: u32 = 10;
        pub const SIN: u32 = 13;
        pub const COS: u32 = 14;
        pub const ASIN: u32 = 16;
        pub const ACOS: u32 = 17;
        pub const POW: u32 = 26;
        pub const EXP: u32 = 27;
        pub const LOG: u32 = 28;
        pub const EXP2: u32 = 29;
        pub const LOG2: u32 = 30;
        pub const SQRT: u32 = 31;
        pub const INVERSE_SQRT: u32 = 32;
        pub const FMIN: u32 = 37;
        pub const UMIN: u32 = 38;
        pub const SMIN: u32 = 39;
        pub const FMAX: u32 = 40;
        pub const UMAX: u32 = 41;
        pub const SMAX: u32 = 42;
        pub const FCLAMP: u32 = 43;
        pub const UCLAMP: u32 = 44;
        pub const SCLAMP: u32 = 45;
        pub const FMIX: u32 = 46;
        pub const FMA: u32 = 50;
        pub const FREXP_STRUCT: u32 = 52;
        pub const LDEXP: u32 = 53;
        pub const PACK_SNORM_4X8: u32 = 54;
        pub const PACK_UNORM_4X8: u32 = 55;
        pub const PACK_SNORM_2X16: u32 = 56;
        pub const PACK_UNORM_2X16: u32 = 57;
        pub const PACK_HALF_2X16: u32 = 58;
        pub const UNPACK_SNORM_2X16: u32 = 60;
        pub const UNPACK_UNORM_2X16: u32 = 61;
        pub const UNPACK_HALF_2X16: u32 = 62;
        pub const UNPACK_SNORM_4X8: u32 = 63;
        pub const UNPACK_UNORM_4X8: u32 = 64;
        pub const LENGTH: u32 = 66;
        pub const CROSS: u32 = 68;
        pub const NORMALIZE: u32 = 69;
        pub const FIND_ILSB: u32 = 73;
        pub const FIND_SMSB: u32 = 74;
        pub const FIND_UMSB: u32 = 75;
        pub const INTERPOLATE_AT_CENTROID: u32 = 76;
        pub const INTERPOLATE_AT_SAMPLE: u32 = 77;
        pub const INTERPOLATE_AT_OFFSET: u32 = 78;
        pub const NMIN: u32 = 79;
        pub const NMAX: u32 = 80;
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Capability {
        Shader = 1,
        Geometry = 2,
        Tessellation = 3,
        Float16 = 9,
        Float64 = 10,
        Int64 = 11,
        Int64Atomics = 12,
        Int16 = 22,
        GeometryPointSize = 24,
        ImageGatherExtended = 25,
        ClipDistance = 32,
        SampleRateShading = 35,
        Int8 = 39,
        SparseResidency = 41,
        Sampled1D = 43,
        Image1D = 44,
        SampledBuffer = 46,
        ImageBuffer = 47,
        StorageImageExtendedFormats = 49,
        ImageQuery = 50,
        DerivativeControl = 51,
        TransformFeedback = 53,
        GeometryStreams = 54,
        StorageImageReadWithoutFormat = 55,
        StorageImageWriteWithoutFormat = 56,
        MultiViewport = 57,
        GroupNonUniform = 61,
        GroupNonUniformVote = 62,
        GroupNonUniformBallot = 64,
        GroupNonUniformShuffle = 65,
        GroupNonUniformShuffleRelative = 66,
        GroupNonUniformQuad = 68,
        DrawParameters = 4427,
        WorkgroupMemoryExplicitLayoutKHR = 4428,
        WorkgroupMemoryExplicitLayout8BitAccessKHR = 4429,
        WorkgroupMemoryExplicitLayout16BitAccessKHR = 4430,
        VariablePointersStorageBuffer = 4441,
        DenormPreserve = 4464,
        DenormFlushToZero = 4465,
        SignedZeroInfNanPreserve = 4466,
        RoundingModeRTE = 4467,
        QuadControlKHR = 5087,
        GeometryShaderPassthroughNV = 5251,
        ShaderViewportIndexLayerEXT = 5254,
        ShaderViewportMaskNV = 5255,
        MeshShadingEXT = 5283,
        ShaderNonUniform = 5301,
        SampledImageArrayNonUniformIndexing = 5307,
        StorageImageArrayNonUniformIndexing = 5309,
        UniformTexelBufferArrayNonUniformIndexing = 5311,
        StorageTexelBufferArrayNonUniformIndexing = 5312,
        VulkanMemoryModel = 5345,
        VulkanMemoryModelDeviceScope = 5346,
        DemoteToHelperInvocation = 5379,
        CooperativeMatrixKHR = 6022,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum AddressingModel {
        Logical = 0,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum MemoryModel {
        GLSL450 = 1,
        Vulkan = 3,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum ExecutionModel {
        Vertex = 0,
        TessellationControl = 1,
        TessellationEvaluation = 2,
        Geometry = 3,
        Fragment = 4,
        GLCompute = 5,
        TaskEXT = 5364,
        MeshEXT = 5365,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum ExecutionMode {
        Invocations = 0,
        SpacingEqual = 1,
        SpacingFractionalEven = 2,
        SpacingFractionalOdd = 3,
        VertexOrderCw = 4,
        VertexOrderCcw = 5,
        OriginUpperLeft = 7,
        OriginLowerLeft = 8,
        EarlyFragmentTests = 9,
        Xfb = 11,
        DepthReplacing = 12,
        LocalSize = 17,
        InputPoints = 19,
        InputLines = 20,
        InputLinesAdjacency = 21,
        Triangles = 22,
        InputTrianglesAdjacency = 23,
        Quads = 24,
        Isolines = 25,
        OutputVertices = 26,
        OutputPoints = 27,
        OutputLineStrip = 28,
        OutputTriangleStrip = 29,
        DenormPreserve = 4459,
        DenormFlushToZero = 4460,
        SignedZeroInfNanPreserve = 4461,
        RoundingModeRTE = 4462,
        RequireFullQuadsKHR = 5089,
        OutputLinesEXT = 5269,
        OutputPrimitivesEXT = 5270,
        OutputTrianglesEXT = 5298,
        MaximallyReconvergesKHR = 6023,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum StorageClass {
        UniformConstant = 0,
        Input = 1,
        Uniform = 2,
        Output = 3,
        Workgroup = 4,
        Private = 6,
        Function = 7,
        PushConstant = 9,
        Image = 11,
        StorageBuffer = 12,
        TaskPayloadWorkgroupEXT = 5402,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum Dim {
        Dim1D = 0,
        Dim2D = 1,
        Dim3D = 2,
        Cube = 3,
        Rect = 4,
        Buffer = 5,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum ImageFormat {
        Unknown = 0,
        Rgba32f = 1,
        Rgba16f = 2,
        R32f = 3,
        Rgba8 = 4,
        Rgba8Snorm = 5,
        Rg32f = 6,
        Rg16f = 7,
        R11fG11fB10f = 8,
        R16f = 9,
        Rgba16 = 10,
        Rgb10A2 = 11,
        Rg16 = 12,
        Rg8 = 13,
        R16 = 14,
        R8 = 15,
        Rgba16Snorm = 16,
        Rg16Snorm = 17,
        Rg8Snorm = 18,
        R16Snorm = 19,
        R8Snorm = 20,
        Rgba32i = 21,
        Rgba16i = 22,
        Rgba8i = 23,
        R32i = 24,
        Rg32i = 25,
        Rg16i = 26,
        Rg8i = 27,
        R16i = 28,
        R8i = 29,
        Rgba32ui = 30,
        Rgba16ui = 31,
        Rgba8ui = 32,
        R32ui = 33,
        Rgb10a2ui = 34,
        Rg32ui = 35,
        Rg16ui = 36,
        Rg8ui = 37,
        R16ui = 38,
        R8ui = 39,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum Decoration {
        RelaxedPrecision = 0,
        Block = 2,
        ArrayStride = 6,
        BuiltIn = 11,
        NoPerspective = 13,
        Flat = 14,
        Patch = 15,
        Aliased = 20,
        Coherent = 23,
        NonWritable = 24,
        Stream = 29,
        Location = 30,
        Component = 31,
        Index = 32,
        Binding = 33,
        DescriptorSet = 34,
        Offset = 35,
        XfbBuffer = 36,
        XfbStride = 37,
        NoContraction = 42,
        PassthroughNV = 5250,
        PerPrimitiveEXT = 5271,
        NonUniform = 5300,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum BuiltIn {
        Position = 0,
        PointSize = 1,
        ClipDistance = 3,
        VertexId = 5,
        InstanceId = 6,
        PrimitiveId = 7,
        InvocationId = 8,
        Layer = 9,
        ViewportIndex = 10,
        TessLevelOuter = 11,
        TessLevelInner = 12,
        TessCoord = 13,
        PatchVertices = 14,
        FragCoord = 15,
        PointCoord = 16,
        FrontFacing = 17,
        SampleId = 18,
        SampleMask = 20,
        FragDepth = 22,
        HelperInvocation = 23,
        NumWorkgroups = 24,
        WorkgroupId = 26,
        LocalInvocationId = 27,
        SubgroupId = 40,
        SubgroupLocalInvocationId = 41,
        VertexIndex = 42,
        InstanceIndex = 43,
        SubgroupEqMask = 4416,
        SubgroupGeMask = 4417,
        SubgroupGtMask = 4418,
        SubgroupLeMask = 4419,
        SubgroupLtMask = 4420,
        BaseVertex = 4424,
        BaseInstance = 4425,
        DrawIndex = 4426,
        ViewportMaskNV = 5253,
        PrimitivePointIndicesEXT = 5294,
        PrimitiveLineIndicesEXT = 5295,
        PrimitiveTriangleIndicesEXT = 5296,
        CullPrimitiveEXT = 5299,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum Scope {
        Device = 1,
        Workgroup = 2,
        Subgroup = 3,
        Invocation = 4,
    }

    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum CooperativeMatrixUse {
        MatrixAKHR = 0,
        MatrixBKHR = 1,
        MatrixAccumulatorKHR = 2,
    }

    pub mod selection_control {
        pub const MASK_NONE: u32 = 0x0000;
    }

    pub mod loop_control {
        pub const MASK_NONE: u32 = 0x0000;
        pub const DONT_UNROLL: u32 = 0x0002;
    }

    pub mod function_control {
        pub const MASK_NONE: u32 = 0x0000;
        pub const INLINE: u32 = 0x0001;
        pub const DONT_INLINE: u32 = 0x0002;
    }

    pub mod memory_semantics {
        pub const NONE: u32 = 0x0000;
        pub const ACQUIRE_RELEASE: u32 = 0x0008;
        pub const UNIFORM_MEMORY: u32 = 0x0040;
        pub const WORKGROUP_MEMORY: u32 = 0x0100;
        pub const ATOMIC_COUNTER_MEMORY: u32 = 0x0400;
        pub const IMAGE_MEMORY: u32 = 0x0800;
        pub const MAKE_AVAILABLE: u32 = 0x2000;
        pub const MAKE_VISIBLE: u32 = 0x4000;
    }

    pub mod memory_access {
        pub const NONE: u32 = 0x0000;
        pub const MAKE_POINTER_AVAILABLE: u32 = 0x0008;
        pub const MAKE_POINTER_VISIBLE: u32 = 0x0010;
        pub const NON_PRIVATE_POINTER: u32 = 0x0020;
    }

    pub mod image_operands {
        pub const NONE: u32 = 0x0000;
        pub const BIAS: u32 = 0x0001;
        pub const LOD: u32 = 0x0002;
        pub const GRAD: u32 = 0x0004;
        pub const CONST_OFFSET: u32 = 0x0008;
        pub const OFFSET: u32 = 0x0010;
        pub const CONST_OFFSETS: u32 = 0x0020;
        pub const SAMPLE: u32 = 0x0040;
        pub const MIN_LOD: u32 = 0x0080;
    }
}

#[inline]
const fn make_word0(op: spv::Op, word_count: usize) -> u32 {
    (op as u32) | ((word_count as u32) << 16)
}

fn push_string(words: &mut Vec<u32>, s: &str) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b0 = u32::from(bytes[i]);
        let b1 = bytes.get(i + 1).copied().map_or(0, u32::from);
        let b2 = bytes.get(i + 2).copied().map_or(0, u32::from);
        let b3 = bytes.get(i + 3).copied().map_or(0, u32::from);
        words.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        i += 4;
    }
    if bytes.len().is_multiple_of(4) {
        words.push(0);
    }
}

fn push_literal(words: &mut Vec<u32>, lit: Literal) {
    match lit {
        Literal::U32(v) => words.push(v),
        Literal::I32(v) => words.push(v as u32),
        Literal::U64(v) => {
            words.push(v as u32);
            words.push((v >> 32) as u32);
        }
        Literal::I64(v) => {
            let u = v as u64;
            words.push(u as u32);
            words.push((u >> 32) as u32);
        }
        Literal::F32(v) => words.push(v.to_bits()),
        Literal::F64(v) => {
            let u = v.to_bits();
            words.push(u as u32);
            words.push((u >> 32) as u32);
        }
    }
}

#[inline]
fn push_id(words: &mut Vec<u32>, id: Id) {
    debug_assert!(id.value != 0, "Attempted to emit invalid SPIR-V Id(0)");
    words.push(id.value);
}

#[derive(Default)]
struct Stream {
    words: Vec<u32>,
}

impl Stream {
    #[inline]
    fn begin_op(&mut self, op: spv::Op) -> usize {
        let idx = self.words.len();
        self.words.push(op as u32);
        idx
    }

    #[inline]
    fn begin_op_id(
        &mut self,
        op: spv::Op,
        result_type: Option<Id>,
        bound: &mut u32,
    ) -> (usize, Id) {
        let idx = self.words.len();
        self.words.push(op as u32);
        if let Some(ty) = result_type {
            debug_assert!(ty.value != 0, "result_type must be valid");
            self.words.push(ty.value);
        }
        *bound += 1;
        let id = Id::new(*bound);
        self.words.push(id.value);
        (idx, id)
    }

    #[inline]
    fn finish_op(&mut self, op_index: usize) {
        let count = self.words.len() - op_index;
        self.words[op_index] |= (count as u32) << 16;
    }
}

#[derive(Default)]
struct Declarations {
    stream: Stream,
    existing: HashMap<Vec<u32>, u32>,
}

impl Declarations {
    fn emit_dedup(
        &mut self,
        op: spv::Op,
        result_type: Option<Id>,
        bound: &mut u32,
        write_operands: impl FnOnce(&mut Vec<u32>),
    ) -> Id {
        let id_offset = if result_type.is_some() { 2 } else { 1 };
        let (op_index, id) = self.stream.begin_op_id(op, result_type, bound);
        write_operands(&mut self.stream.words);
        let mut key = self.stream.words[op_index..].to_vec();
        key[id_offset] = 0;
        if let Some(&existing_id) = self.existing.get(&key) {
            self.stream.words.truncate(op_index);
            *bound -= 1;
            return Id::new(existing_id);
        }
        self.stream.finish_op(op_index);
        self.existing.insert(key, id.value);
        id
    }
}

/// Safe Rust SPIR-V module builder mirroring Sirit's `Sirit::Module`.
pub struct Module {
    version: u32,
    bound: u32,
    extensions: BTreeSet<String>,
    capabilities: BTreeSet<spv::Capability>,
    glsl_std_450: Option<Id>,
    addressing_model: spv::AddressingModel,
    memory_model: spv::MemoryModel,
    ext_inst_imports: Stream,
    entry_points: Stream,
    execution_modes: Stream,
    debug: Stream,
    debug_name: Stream,
    annotations: Stream,
    declarations: Declarations,
    global_variables: Stream,
    code: Stream,
    deferred_phi_nodes: Vec<usize>,
}

impl Module {
    /// Creates a new SPIR-V module targeting `version` (e.g. `0x0001_0500` for SPIR-V 1.5).
    pub fn new(version: u32) -> Self {
        Self {
            version,
            bound: 0,
            extensions: BTreeSet::new(),
            capabilities: BTreeSet::new(),
            glsl_std_450: None,
            addressing_model: spv::AddressingModel::Logical,
            memory_model: spv::MemoryModel::GLSL450,
            ext_inst_imports: Stream::default(),
            entry_points: Stream::default(),
            execution_modes: Stream::default(),
            debug: Stream::default(),
            debug_name: Stream::default(),
            annotations: Stream::default(),
            declarations: Declarations::default(),
            global_variables: Stream::default(),
            code: Stream::default(),
            deferred_phi_nodes: Vec::new(),
        }
    }

    /// Assembles the module into a SPIR-V word stream.
    pub fn assemble(&self) -> Vec<u32> {
        let mut words = Vec::with_capacity(
            5 + self.capabilities.len() * 2
                + self.extensions.len() * 6
                + self.ext_inst_imports.words.len()
                + 3
                + self.entry_points.words.len()
                + self.execution_modes.words.len()
                + self.debug.words.len()
                + self.debug_name.words.len()
                + self.annotations.words.len()
                + self.declarations.stream.words.len()
                + self.global_variables.words.len()
                + self.code.words.len(),
        );
        words.extend_from_slice(&[
            SPIRV_MAGIC_NUMBER,
            self.version,
            GENERATOR_MAGIC_NUMBER,
            self.bound + 1,
            0,
        ]);

        for &cap in &self.capabilities {
            words.push(make_word0(spv::Op::Capability, 2));
            words.push(cap as u32);
        }

        for ext in &self.extensions {
            let start = words.len();
            words.push(spv::Op::Extension as u32);
            push_string(&mut words, ext);
            let count = words.len() - start;
            words[start] |= (count as u32) << 16;
        }

        words.extend_from_slice(&self.ext_inst_imports.words);

        words.extend_from_slice(&[
            make_word0(spv::Op::MemoryModel, 3),
            self.addressing_model as u32,
            self.memory_model as u32,
        ]);

        words.extend_from_slice(&self.entry_points.words);
        words.extend_from_slice(&self.execution_modes.words);
        words.extend_from_slice(&self.debug.words);
        words.extend_from_slice(&self.debug_name.words);
        words.extend_from_slice(&self.annotations.words);
        words.extend_from_slice(&self.declarations.stream.words);
        words.extend_from_slice(&self.global_variables.words);
        words.extend_from_slice(&self.code.words);

        words
    }

    /// Patches deferred phi instructions, calling `func(arg_index, parent_label)` for each operand.
    pub fn patch_deferred_phi<F>(&mut self, mut func: F)
    where
        F: FnMut(usize, Id) -> (Id, Id),
    {
        for &phi_index in &self.deferred_phi_nodes {
            let first_word = self.code.words[phi_index];
            debug_assert_eq!(first_word & 0xffff, spv::Op::Phi as u32);
            let num_words = (first_word >> 16) as usize;
            let num_args = (num_words - 3) / 2;
            let mut cursor = phi_index + 3;
            for arg in 0..num_args {
                let current_parent = Id::new(self.code.words[cursor + 1]);
                let (variable, parent) = func(arg, current_parent);
                self.code.words[cursor] = variable.value;
                self.code.words[cursor + 1] = parent.value;
                cursor += 2;
            }
        }
    }

    /// Adds a SPIR-V extension.
    pub fn add_extension(&mut self, extension_name: impl Into<String>) {
        self.extensions.insert(extension_name.into());
    }

    /// Adds a module capability.
    pub fn add_capability(&mut self, capability: spv::Capability) {
        self.capabilities.insert(capability);
    }

    /// Sets the module's addressing and memory models.
    pub fn set_memory_model(
        &mut self,
        addressing_model: spv::AddressingModel,
        memory_model: spv::MemoryModel,
    ) {
        self.addressing_model = addressing_model;
        self.memory_model = memory_model;
    }

    /// Adds an entry point declaration.
    pub fn add_entry_point(
        &mut self,
        execution_model: spv::ExecutionModel,
        entry_point: Id,
        name: &str,
        interfaces: &[Id],
    ) {
        let idx = self.entry_points.begin_op(spv::Op::EntryPoint);
        self.entry_points.words.push(execution_model as u32);
        push_id(&mut self.entry_points.words, entry_point);
        push_string(&mut self.entry_points.words, name);
        for &iface in interfaces {
            push_id(&mut self.entry_points.words, iface);
        }
        self.entry_points.finish_op(idx);
    }

    /// Declares an execution mode for an entry point.
    pub fn add_execution_mode(
        &mut self,
        entry_point: Id,
        mode: spv::ExecutionMode,
        literals: &[u32],
    ) {
        let idx = self.execution_modes.begin_op(spv::Op::ExecutionMode);
        push_id(&mut self.execution_modes.words, entry_point);
        self.execution_modes.words.push(mode as u32);
        self.execution_modes.words.extend_from_slice(literals);
        self.execution_modes.finish_op(idx);
    }

    /// Inserts an existing label into the code stream.
    pub fn add_label(&mut self, label: Id) -> Id {
        debug_assert!(label.value != 0);
        self.code.words.push(make_word0(spv::Op::Label, 2));
        self.code.words.push(label.value);
        label
    }

    /// Allocates and inserts a fresh label into the code stream.
    pub fn add_new_label(&mut self) -> Id {
        let label = self.op_label();
        self.add_label(label)
    }

    /// Declares a function-local variable in the code stream.
    pub fn add_local_variable(
        &mut self,
        result_type: Id,
        storage_class: spv::StorageClass,
        initializer: Option<Id>,
    ) -> Id {
        let (idx, id) =
            self.code.begin_op_id(spv::Op::Variable, Some(result_type), &mut self.bound);
        self.code.words.push(storage_class as u32);
        if let Some(init) = initializer {
            push_id(&mut self.code.words, init);
        }
        self.code.finish_op(idx);
        id
    }

    /// Declares a module-global variable.
    pub fn add_global_variable(
        &mut self,
        result_type: Id,
        storage_class: spv::StorageClass,
        initializer: Option<Id>,
    ) -> Id {
        let (idx, id) = self.global_variables.begin_op_id(
            spv::Op::Variable,
            Some(result_type),
            &mut self.bound,
        );
        self.global_variables.words.push(storage_class as u32);
        if let Some(init) = initializer {
            push_id(&mut self.global_variables.words, init);
        }
        self.global_variables.finish_op(idx);
        id
    }

    // -------------------------------------------------------------------------
    // Types (deduplicated)
    // -------------------------------------------------------------------------

    /// Returns `OpTypeVoid`.
    pub fn type_void(&mut self) -> Id {
        self.declarations.emit_dedup(spv::Op::TypeVoid, None, &mut self.bound, |_| {})
    }

    /// Returns `OpTypeBool`.
    pub fn type_bool(&mut self) -> Id {
        self.declarations.emit_dedup(spv::Op::TypeBool, None, &mut self.bound, |_| {})
    }

    /// Returns `OpTypeInt`.
    pub fn type_int(&mut self, width: u32, is_signed: bool) -> Id {
        self.declarations.emit_dedup(spv::Op::TypeInt, None, &mut self.bound, |w| {
            w.push(width);
            w.push(u32::from(is_signed));
        })
    }

    /// Returns signed `OpTypeInt`.
    pub fn type_sint(&mut self, width: u32) -> Id {
        self.type_int(width, true)
    }

    /// Returns unsigned `OpTypeInt`.
    pub fn type_uint(&mut self, width: u32) -> Id {
        self.type_int(width, false)
    }

    /// Returns `OpTypeFloat`.
    pub fn type_float(&mut self, width: u32) -> Id {
        self.declarations.emit_dedup(spv::Op::TypeFloat, None, &mut self.bound, |w| {
            w.push(width);
        })
    }

    /// Returns `OpTypeVector`.
    pub fn type_vector(&mut self, component_type: Id, component_count: u32) -> Id {
        debug_assert!(component_count >= 2);
        self.declarations.emit_dedup(spv::Op::TypeVector, None, &mut self.bound, |w| {
            push_id(w, component_type);
            w.push(component_count);
        })
    }

    /// Returns `OpTypeImage`.
    #[allow(clippy::too_many_arguments)]
    pub fn type_image(
        &mut self,
        sampled_type: Id,
        dim: spv::Dim,
        depth: u32,
        arrayed: bool,
        ms: bool,
        sampled: u32,
        image_format: spv::ImageFormat,
    ) -> Id {
        self.declarations.emit_dedup(spv::Op::TypeImage, None, &mut self.bound, |w| {
            push_id(w, sampled_type);
            w.push(dim as u32);
            w.push(depth);
            w.push(u32::from(arrayed));
            w.push(u32::from(ms));
            w.push(sampled);
            w.push(image_format as u32);
        })
    }

    /// Returns `OpTypeSampledImage`.
    pub fn type_sampled_image(&mut self, image_type: Id) -> Id {
        self.declarations.emit_dedup(spv::Op::TypeSampledImage, None, &mut self.bound, |w| {
            push_id(w, image_type);
        })
    }

    /// Returns `OpTypeArray`.
    pub fn type_array(&mut self, element_type: Id, length: Id) -> Id {
        self.declarations.emit_dedup(spv::Op::TypeArray, None, &mut self.bound, |w| {
            push_id(w, element_type);
            push_id(w, length);
        })
    }

    /// Returns `OpTypeRuntimeArray`.
    pub fn type_runtime_array(&mut self, element_type: Id) -> Id {
        self.declarations.emit_dedup(spv::Op::TypeRuntimeArray, None, &mut self.bound, |w| {
            push_id(w, element_type);
        })
    }

    /// Returns `OpTypeStruct`.
    pub fn type_struct(&mut self, members: &[Id]) -> Id {
        self.declarations.emit_dedup(spv::Op::TypeStruct, None, &mut self.bound, |w| {
            for &m in members {
                push_id(w, m);
            }
        })
    }

    /// Returns `OpTypeCooperativeMatrixKHR`.
    pub fn type_cooperative_matrix_khr(
        &mut self,
        component_type: Id,
        scope: Id,
        rows: Id,
        columns: Id,
        use_kind: Id,
    ) -> Id {
        self.declarations.emit_dedup(
            spv::Op::TypeCooperativeMatrixKHR,
            None,
            &mut self.bound,
            |w| {
                push_id(w, component_type);
                push_id(w, scope);
                push_id(w, rows);
                push_id(w, columns);
                push_id(w, use_kind);
            },
        )
    }

    /// Returns `OpTypePointer`.
    pub fn type_pointer(&mut self, storage_class: spv::StorageClass, ty: Id) -> Id {
        self.declarations.emit_dedup(spv::Op::TypePointer, None, &mut self.bound, |w| {
            w.push(storage_class as u32);
            push_id(w, ty);
        })
    }

    /// Returns `OpTypeFunction`.
    pub fn type_function(&mut self, return_type: Id, arguments: &[Id]) -> Id {
        self.declarations.emit_dedup(spv::Op::TypeFunction, None, &mut self.bound, |w| {
            push_id(w, return_type);
            for &arg in arguments {
                push_id(w, arg);
            }
        })
    }

    // -------------------------------------------------------------------------
    // Constants (deduplicated)
    // -------------------------------------------------------------------------

    /// Returns `OpConstantTrue`.
    pub fn constant_true(&mut self, result_type: Id) -> Id {
        self.declarations.emit_dedup(
            spv::Op::ConstantTrue,
            Some(result_type),
            &mut self.bound,
            |_| {},
        )
    }

    /// Returns `OpConstantFalse`.
    pub fn constant_false(&mut self, result_type: Id) -> Id {
        self.declarations.emit_dedup(
            spv::Op::ConstantFalse,
            Some(result_type),
            &mut self.bound,
            |_| {},
        )
    }

    /// Returns `OpConstant`.
    pub fn constant(&mut self, result_type: Id, literal: impl Into<Literal>) -> Id {
        let lit = literal.into();
        self.declarations.emit_dedup(spv::Op::Constant, Some(result_type), &mut self.bound, |w| {
            push_literal(w, lit);
        })
    }

    /// Returns `OpConstantComposite`.
    pub fn constant_composite(&mut self, result_type: Id, constituents: &[Id]) -> Id {
        self.declarations.emit_dedup(
            spv::Op::ConstantComposite,
            Some(result_type),
            &mut self.bound,
            |w| {
                for &c in constituents {
                    push_id(w, c);
                }
            },
        )
    }

    /// Returns `OpConstantNull`.
    pub fn constant_null(&mut self, result_type: Id) -> Id {
        self.declarations.emit_dedup(
            spv::Op::ConstantNull,
            Some(result_type),
            &mut self.bound,
            |_| {},
        )
    }

    // -------------------------------------------------------------------------
    // Debug & Annotations
    // -------------------------------------------------------------------------

    /// Assigns a debug `OpName` to `target` and returns `target`.
    pub fn name(&mut self, target: Id, name: &str) -> Id {
        let idx = self.debug_name.begin_op(spv::Op::Name);
        push_id(&mut self.debug_name.words, target);
        push_string(&mut self.debug_name.words, name);
        self.debug_name.finish_op(idx);
        target
    }

    /// Assigns a debug `OpMemberName` to a struct member and returns `ty`.
    pub fn member_name(&mut self, ty: Id, member: u32, name: &str) -> Id {
        let idx = self.debug_name.begin_op(spv::Op::MemberName);
        push_id(&mut self.debug_name.words, ty);
        self.debug_name.words.push(member);
        push_string(&mut self.debug_name.words, name);
        self.debug_name.finish_op(idx);
        ty
    }

    /// Emits `OpDecorate`.
    pub fn decorate(&mut self, target: Id, decoration: spv::Decoration, literals: &[u32]) {
        let idx = self.annotations.begin_op(spv::Op::Decorate);
        push_id(&mut self.annotations.words, target);
        self.annotations.words.push(decoration as u32);
        self.annotations.words.extend_from_slice(literals);
        self.annotations.finish_op(idx);
    }

    /// Emits `OpMemberDecorate`.
    pub fn member_decorate(
        &mut self,
        structure_type: Id,
        member: u32,
        decoration: spv::Decoration,
        literals: &[u32],
    ) {
        let idx = self.annotations.begin_op(spv::Op::MemberDecorate);
        push_id(&mut self.annotations.words, structure_type);
        self.annotations.words.push(member);
        self.annotations.words.push(decoration as u32);
        self.annotations.words.extend_from_slice(literals);
        self.annotations.finish_op(idx);
    }

    // -------------------------------------------------------------------------
    // Functions
    // -------------------------------------------------------------------------

    /// Emits `OpFunction`.
    pub fn op_function(&mut self, result_type: Id, function_control: u32, function_type: Id) -> Id {
        let (idx, id) =
            self.code.begin_op_id(spv::Op::Function, Some(result_type), &mut self.bound);
        self.code.words.push(function_control);
        push_id(&mut self.code.words, function_type);
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpFunctionEnd`.
    pub fn op_function_end(&mut self) {
        let idx = self.code.begin_op(spv::Op::FunctionEnd);
        self.code.finish_op(idx);
    }

    /// Emits `OpFunctionCall`.
    pub fn op_function_call(&mut self, result_type: Id, function: Id, arguments: &[Id]) -> Id {
        let (idx, id) =
            self.code.begin_op_id(spv::Op::FunctionCall, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, function);
        for &arg in arguments {
            push_id(&mut self.code.words, arg);
        }
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpFunctionParameter`.
    pub fn op_function_parameter(&mut self, result_type: Id) -> Id {
        let (idx, id) =
            self.code.begin_op_id(spv::Op::FunctionParameter, Some(result_type), &mut self.bound);
        self.code.finish_op(idx);
        id
    }

    // -------------------------------------------------------------------------
    // Control Flow
    // -------------------------------------------------------------------------

    /// Emits `OpPhi`. `operands` must be alternating `(value, parent_block)` pairs.
    pub fn op_phi(&mut self, result_type: Id, operands: &[Id]) -> Id {
        debug_assert!(operands.len().is_multiple_of(2));
        let (idx, id) = self.code.begin_op_id(spv::Op::Phi, Some(result_type), &mut self.bound);
        for &op in operands {
            push_id(&mut self.code.words, op);
        }
        self.code.finish_op(idx);
        id
    }

    /// Emits a deferred `OpPhi` whose value operands are patched later via `patch_deferred_phi`.
    pub fn deferred_op_phi(&mut self, result_type: Id, blocks: &[Id]) -> Id {
        let phi_index = self.code.words.len();
        self.deferred_phi_nodes.push(phi_index);
        let (idx, id) = self.code.begin_op_id(spv::Op::Phi, Some(result_type), &mut self.bound);
        for &block in blocks {
            self.code.words.push(0);
            push_id(&mut self.code.words, block);
        }
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpLoopMerge`.
    pub fn op_loop_merge(
        &mut self,
        merge_block: Id,
        continue_target: Id,
        loop_control: u32,
        literals: &[Id],
    ) {
        let idx = self.code.begin_op(spv::Op::LoopMerge);
        push_id(&mut self.code.words, merge_block);
        push_id(&mut self.code.words, continue_target);
        self.code.words.push(loop_control);
        for &lit in literals {
            push_id(&mut self.code.words, lit);
        }
        self.code.finish_op(idx);
    }

    /// Emits `OpSelectionMerge`.
    pub fn op_selection_merge(&mut self, merge_block: Id, selection_control: u32) {
        let idx = self.code.begin_op(spv::Op::SelectionMerge);
        push_id(&mut self.code.words, merge_block);
        self.code.words.push(selection_control);
        self.code.finish_op(idx);
    }

    /// Reserves a fresh label ID without emitting `OpLabel` yet.
    pub fn op_label(&mut self) -> Id {
        self.bound += 1;
        Id::new(self.bound)
    }

    /// Emits `OpBranch`.
    pub fn op_branch(&mut self, target_label: Id) {
        let idx = self.code.begin_op(spv::Op::Branch);
        push_id(&mut self.code.words, target_label);
        self.code.finish_op(idx);
    }

    /// Emits `OpBranchConditional`.
    pub fn op_branch_conditional(&mut self, condition: Id, true_label: Id, false_label: Id) {
        let idx = self.code.begin_op(spv::Op::BranchConditional);
        push_id(&mut self.code.words, condition);
        push_id(&mut self.code.words, true_label);
        push_id(&mut self.code.words, false_label);
        self.code.finish_op(idx);
    }

    /// Emits `OpSwitch`.
    pub fn op_switch(&mut self, selector: Id, default_label: Id, literals: &[u32], labels: &[Id]) {
        debug_assert_eq!(literals.len(), labels.len());
        let idx = self.code.begin_op(spv::Op::Switch);
        push_id(&mut self.code.words, selector);
        push_id(&mut self.code.words, default_label);
        for (&lit, &label) in literals.iter().zip(labels.iter()) {
            self.code.words.push(lit);
            push_id(&mut self.code.words, label);
        }
        self.code.finish_op(idx);
    }

    /// Emits `OpReturn`.
    pub fn op_return(&mut self) {
        let idx = self.code.begin_op(spv::Op::Return);
        self.code.finish_op(idx);
    }

    /// Emits `OpUnreachable`.
    pub fn op_unreachable(&mut self) {
        let idx = self.code.begin_op(spv::Op::Unreachable);
        self.code.finish_op(idx);
    }

    /// Emits `OpReturnValue`.
    pub fn op_return_value(&mut self, value: Id) {
        let idx = self.code.begin_op(spv::Op::ReturnValue);
        push_id(&mut self.code.words, value);
        self.code.finish_op(idx);
    }

    /// Emits `OpKill`.
    pub fn op_kill(&mut self) {
        let idx = self.code.begin_op(spv::Op::Kill);
        self.code.finish_op(idx);
    }

    /// Emits `OpDemoteToHelperInvocation`.
    pub fn op_demote_to_helper_invocation(&mut self) {
        let idx = self.code.begin_op(spv::Op::DemoteToHelperInvocation);
        self.code.finish_op(idx);
    }

    // -------------------------------------------------------------------------
    // Memory & Composites
    // -------------------------------------------------------------------------

    /// Emits `OpImageTexelPointer`.
    pub fn op_image_texel_pointer(
        &mut self,
        result_type: Id,
        image: Id,
        coordinate: Id,
        sample: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::ImageTexelPointer, result_type, image, coordinate, sample)
    }

    /// Emits `OpLoad` with optional raw memory access operand words.
    pub fn op_load(&mut self, result_type: Id, pointer: Id, memory_access: &[u32]) -> Id {
        let (idx, id) = self.code.begin_op_id(spv::Op::Load, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, pointer);
        self.code.words.extend_from_slice(memory_access);
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpStore` with optional raw memory access operand words.
    pub fn op_store(&mut self, pointer: Id, object: Id, memory_access: &[u32]) {
        let idx = self.code.begin_op(spv::Op::Store);
        push_id(&mut self.code.words, pointer);
        push_id(&mut self.code.words, object);
        self.code.words.extend_from_slice(memory_access);
        self.code.finish_op(idx);
    }

    /// Emits `OpAccessChain`.
    pub fn op_access_chain(&mut self, result_type: Id, base: Id, indexes: &[Id]) -> Id {
        debug_assert!(!indexes.is_empty());
        let (idx, id) =
            self.code.begin_op_id(spv::Op::AccessChain, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, base);
        for &i in indexes {
            push_id(&mut self.code.words, i);
        }
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpVectorExtractDynamic`.
    pub fn op_vector_extract_dynamic(&mut self, result_type: Id, vector: Id, index: Id) -> Id {
        self.emit_binary(spv::Op::VectorExtractDynamic, result_type, vector, index)
    }

    /// Emits `OpVectorInsertDynamic`.
    pub fn op_vector_insert_dynamic(
        &mut self,
        result_type: Id,
        vector: Id,
        component: Id,
        index: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::VectorInsertDynamic, result_type, vector, component, index)
    }

    /// Emits `OpVectorShuffle`.
    pub fn op_vector_shuffle(
        &mut self,
        result_type: Id,
        vector_1: Id,
        vector_2: Id,
        components: &[u32],
    ) -> Id {
        let (idx, id) =
            self.code.begin_op_id(spv::Op::VectorShuffle, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, vector_1);
        push_id(&mut self.code.words, vector_2);
        self.code.words.extend_from_slice(components);
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpCompositeInsert`.
    pub fn op_composite_insert(
        &mut self,
        result_type: Id,
        object: Id,
        composite: Id,
        indexes: &[u32],
    ) -> Id {
        let (idx, id) =
            self.code.begin_op_id(spv::Op::CompositeInsert, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, object);
        push_id(&mut self.code.words, composite);
        self.code.words.extend_from_slice(indexes);
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpCompositeExtract`.
    pub fn op_composite_extract(&mut self, result_type: Id, composite: Id, indexes: &[u32]) -> Id {
        let (idx, id) =
            self.code.begin_op_id(spv::Op::CompositeExtract, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, composite);
        self.code.words.extend_from_slice(indexes);
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpCompositeConstruct`.
    pub fn op_composite_construct(&mut self, result_type: Id, ids: &[Id]) -> Id {
        debug_assert!(!ids.is_empty());
        let (idx, id) =
            self.code.begin_op_id(spv::Op::CompositeConstruct, Some(result_type), &mut self.bound);
        for &elem in ids {
            push_id(&mut self.code.words, elem);
        }
        self.code.finish_op(idx);
        id
    }

    // -------------------------------------------------------------------------
    // Misc & Geometry & Mesh
    // -------------------------------------------------------------------------

    /// Emits `OpUndef`.
    pub fn op_undef(&mut self, result_type: Id) -> Id {
        let (idx, id) = self.code.begin_op_id(spv::Op::Undef, Some(result_type), &mut self.bound);
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpEmitVertex`.
    pub fn op_emit_vertex(&mut self) {
        let idx = self.code.begin_op(spv::Op::EmitVertex);
        self.code.finish_op(idx);
    }

    /// Emits `OpEndPrimitive`.
    pub fn op_end_primitive(&mut self) {
        let idx = self.code.begin_op(spv::Op::EndPrimitive);
        self.code.finish_op(idx);
    }

    /// Emits `OpEmitStreamVertex`.
    pub fn op_emit_stream_vertex(&mut self, stream: Id) {
        let idx = self.code.begin_op(spv::Op::EmitStreamVertex);
        push_id(&mut self.code.words, stream);
        self.code.finish_op(idx);
    }

    /// Emits `OpEndStreamPrimitive`.
    pub fn op_end_stream_primitive(&mut self, stream: Id) {
        let idx = self.code.begin_op(spv::Op::EndStreamPrimitive);
        push_id(&mut self.code.words, stream);
        self.code.finish_op(idx);
    }

    /// Emits `OpSetMeshOutputsEXT`.
    pub fn op_set_mesh_outputs_ext(&mut self, vertex_count: Id, primitive_count: Id) {
        let idx = self.code.begin_op(spv::Op::SetMeshOutputsEXT);
        push_id(&mut self.code.words, vertex_count);
        push_id(&mut self.code.words, primitive_count);
        self.code.finish_op(idx);
    }

    /// Emits `OpEmitMeshTasksEXT` (terminator).
    pub fn op_emit_mesh_tasks_ext(&mut self, group_x: Id, group_y: Id, group_z: Id, payload: Id) {
        let idx = self.code.begin_op(spv::Op::EmitMeshTasksEXT);
        push_id(&mut self.code.words, group_x);
        push_id(&mut self.code.words, group_y);
        push_id(&mut self.code.words, group_z);
        push_id(&mut self.code.words, payload);
        self.code.finish_op(idx);
    }

    // -------------------------------------------------------------------------
    // Cooperative Matrix KHR
    // -------------------------------------------------------------------------

    /// Emits `OpCooperativeMatrixLoadKHR`.
    pub fn op_cooperative_matrix_load_khr(
        &mut self,
        result_type: Id,
        pointer: Id,
        layout: Id,
        stride: Id,
        memory_operands: &[u32],
    ) -> Id {
        let (idx, id) = self.code.begin_op_id(
            spv::Op::CooperativeMatrixLoadKHR,
            Some(result_type),
            &mut self.bound,
        );
        push_id(&mut self.code.words, pointer);
        push_id(&mut self.code.words, layout);
        push_id(&mut self.code.words, stride);
        self.code.words.extend_from_slice(memory_operands);
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpCooperativeMatrixStoreKHR`.
    pub fn op_cooperative_matrix_store_khr(
        &mut self,
        pointer: Id,
        object: Id,
        layout: Id,
        stride: Id,
        memory_operands: &[u32],
    ) {
        let idx = self.code.begin_op(spv::Op::CooperativeMatrixStoreKHR);
        push_id(&mut self.code.words, pointer);
        push_id(&mut self.code.words, object);
        push_id(&mut self.code.words, layout);
        push_id(&mut self.code.words, stride);
        self.code.words.extend_from_slice(memory_operands);
        self.code.finish_op(idx);
    }

    /// Emits `OpCooperativeMatrixMulAddKHR`.
    pub fn op_cooperative_matrix_mul_add_khr(
        &mut self,
        result_type: Id,
        a: Id,
        b: Id,
        c: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::CooperativeMatrixMulAddKHR, result_type, a, b, c)
    }

    // -------------------------------------------------------------------------
    // Barriers
    // -------------------------------------------------------------------------

    /// Emits `OpControlBarrier`.
    pub fn op_control_barrier(&mut self, execution: Id, memory: Id, semantics: Id) {
        let idx = self.code.begin_op(spv::Op::ControlBarrier);
        push_id(&mut self.code.words, execution);
        push_id(&mut self.code.words, memory);
        push_id(&mut self.code.words, semantics);
        self.code.finish_op(idx);
    }

    /// Emits `OpMemoryBarrier`.
    pub fn op_memory_barrier(&mut self, scope: Id, semantics: Id) {
        let idx = self.code.begin_op(spv::Op::MemoryBarrier);
        push_id(&mut self.code.words, scope);
        push_id(&mut self.code.words, semantics);
        self.code.finish_op(idx);
    }

    // -------------------------------------------------------------------------
    // Logical & Comparisons
    // -------------------------------------------------------------------------

    /// Emits `OpIsNan`.
    pub fn op_is_nan(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::IsNan, result_type, operand)
    }

    /// Emits `OpLogicalNotEqual`.
    pub fn op_logical_not_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::LogicalNotEqual, result_type, a, b)
    }

    /// Emits `OpLogicalOr`.
    pub fn op_logical_or(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::LogicalOr, result_type, a, b)
    }

    /// Emits `OpLogicalAnd`.
    pub fn op_logical_and(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::LogicalAnd, result_type, a, b)
    }

    /// Emits `OpLogicalNot`.
    pub fn op_logical_not(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::LogicalNot, result_type, operand)
    }

    /// Emits `OpSelect`.
    pub fn op_select(&mut self, result_type: Id, cond: Id, a: Id, b: Id) -> Id {
        self.emit_ternary(spv::Op::Select, result_type, cond, a, b)
    }

    /// Emits `OpIEqual`.
    pub fn op_i_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::IEqual, result_type, a, b)
    }

    /// Emits `OpINotEqual`.
    pub fn op_i_not_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::INotEqual, result_type, a, b)
    }

    /// Emits `OpUGreaterThan`.
    pub fn op_u_greater_than(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::UGreaterThan, result_type, a, b)
    }

    /// Emits `OpSGreaterThan`.
    pub fn op_s_greater_than(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::SGreaterThan, result_type, a, b)
    }

    /// Emits `OpUGreaterThanEqual`.
    pub fn op_u_greater_than_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::UGreaterThanEqual, result_type, a, b)
    }

    /// Emits `OpSGreaterThanEqual`.
    pub fn op_s_greater_than_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::SGreaterThanEqual, result_type, a, b)
    }

    /// Emits `OpULessThan`.
    pub fn op_u_less_than(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::ULessThan, result_type, a, b)
    }

    /// Emits `OpSLessThan`.
    pub fn op_s_less_than(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::SLessThan, result_type, a, b)
    }

    /// Emits `OpULessThanEqual`.
    pub fn op_u_less_than_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::ULessThanEqual, result_type, a, b)
    }

    /// Emits `OpSLessThanEqual`.
    pub fn op_s_less_than_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::SLessThanEqual, result_type, a, b)
    }

    /// Emits `OpFOrdEqual`.
    pub fn op_f_ord_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FOrdEqual, result_type, a, b)
    }

    /// Emits `OpFUnordEqual`.
    pub fn op_f_unord_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FUnordEqual, result_type, a, b)
    }

    /// Emits `OpFOrdNotEqual`.
    pub fn op_f_ord_not_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FOrdNotEqual, result_type, a, b)
    }

    /// Emits `OpFUnordNotEqual`.
    pub fn op_f_unord_not_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FUnordNotEqual, result_type, a, b)
    }

    /// Emits `OpFOrdLessThan`.
    pub fn op_f_ord_less_than(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FOrdLessThan, result_type, a, b)
    }

    /// Emits `OpFUnordLessThan`.
    pub fn op_f_unord_less_than(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FUnordLessThan, result_type, a, b)
    }

    /// Emits `OpFOrdGreaterThan`.
    pub fn op_f_ord_greater_than(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FOrdGreaterThan, result_type, a, b)
    }

    /// Emits `OpFUnordGreaterThan`.
    pub fn op_f_unord_greater_than(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FUnordGreaterThan, result_type, a, b)
    }

    /// Emits `OpFOrdLessThanEqual`.
    pub fn op_f_ord_less_than_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FOrdLessThanEqual, result_type, a, b)
    }

    /// Emits `OpFUnordLessThanEqual`.
    pub fn op_f_unord_less_than_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FUnordLessThanEqual, result_type, a, b)
    }

    /// Emits `OpFOrdGreaterThanEqual`.
    pub fn op_f_ord_greater_than_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FOrdGreaterThanEqual, result_type, a, b)
    }

    /// Emits `OpFUnordGreaterThanEqual`.
    pub fn op_f_unord_greater_than_equal(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FUnordGreaterThanEqual, result_type, a, b)
    }

    // -------------------------------------------------------------------------
    // Conversions
    // -------------------------------------------------------------------------

    /// Emits `OpConvertFToU`.
    pub fn op_convert_f_to_u(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::ConvertFToU, result_type, operand)
    }

    /// Emits `OpConvertFToS`.
    pub fn op_convert_f_to_s(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::ConvertFToS, result_type, operand)
    }

    /// Emits `OpConvertSToF`.
    pub fn op_convert_s_to_f(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::ConvertSToF, result_type, operand)
    }

    /// Emits `OpConvertUToF`.
    pub fn op_convert_u_to_f(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::ConvertUToF, result_type, operand)
    }

    /// Emits `OpUConvert`.
    pub fn op_u_convert(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::UConvert, result_type, operand)
    }

    /// Emits `OpSConvert`.
    pub fn op_s_convert(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::SConvert, result_type, operand)
    }

    /// Emits `OpFConvert`.
    pub fn op_f_convert(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::FConvert, result_type, operand)
    }

    /// Emits `OpBitcast`.
    pub fn op_bitcast(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::Bitcast, result_type, operand)
    }

    // -------------------------------------------------------------------------
    // Bit Operations
    // -------------------------------------------------------------------------

    /// Emits `OpShiftRightLogical`.
    pub fn op_shift_right_logical(&mut self, result_type: Id, base: Id, shift: Id) -> Id {
        self.emit_binary(spv::Op::ShiftRightLogical, result_type, base, shift)
    }

    /// Emits `OpShiftRightArithmetic`.
    pub fn op_shift_right_arithmetic(&mut self, result_type: Id, base: Id, shift: Id) -> Id {
        self.emit_binary(spv::Op::ShiftRightArithmetic, result_type, base, shift)
    }

    /// Emits `OpShiftLeftLogical`.
    pub fn op_shift_left_logical(&mut self, result_type: Id, base: Id, shift: Id) -> Id {
        self.emit_binary(spv::Op::ShiftLeftLogical, result_type, base, shift)
    }

    /// Emits `OpBitwiseOr`.
    pub fn op_bitwise_or(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::BitwiseOr, result_type, a, b)
    }

    /// Emits `OpBitwiseXor`.
    pub fn op_bitwise_xor(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::BitwiseXor, result_type, a, b)
    }

    /// Emits `OpBitwiseAnd`.
    pub fn op_bitwise_and(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::BitwiseAnd, result_type, a, b)
    }

    /// Emits `OpNot`.
    pub fn op_not(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::Not, result_type, operand)
    }

    /// Emits `OpBitFieldInsert`.
    pub fn op_bit_field_insert(
        &mut self,
        result_type: Id,
        base: Id,
        insert: Id,
        offset: Id,
        count: Id,
    ) -> Id {
        let (idx, id) =
            self.code.begin_op_id(spv::Op::BitFieldInsert, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, base);
        push_id(&mut self.code.words, insert);
        push_id(&mut self.code.words, offset);
        push_id(&mut self.code.words, count);
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpBitFieldSExtract`.
    pub fn op_bit_field_s_extract(
        &mut self,
        result_type: Id,
        base: Id,
        offset: Id,
        count: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::BitFieldSExtract, result_type, base, offset, count)
    }

    /// Emits `OpBitFieldUExtract`.
    pub fn op_bit_field_u_extract(
        &mut self,
        result_type: Id,
        base: Id,
        offset: Id,
        count: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::BitFieldUExtract, result_type, base, offset, count)
    }

    /// Emits `OpBitReverse`.
    pub fn op_bit_reverse(&mut self, result_type: Id, base: Id) -> Id {
        self.emit_unary(spv::Op::BitReverse, result_type, base)
    }

    /// Emits `OpBitCount`.
    pub fn op_bit_count(&mut self, result_type: Id, base: Id) -> Id {
        self.emit_unary(spv::Op::BitCount, result_type, base)
    }

    // -------------------------------------------------------------------------
    // Arithmetic
    // -------------------------------------------------------------------------

    /// Emits `OpSNegate`.
    pub fn op_s_negate(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::SNegate, result_type, operand)
    }

    /// Emits `OpFNegate`.
    pub fn op_f_negate(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::FNegate, result_type, operand)
    }

    /// Emits `OpIAdd`.
    pub fn op_i_add(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::IAdd, result_type, a, b)
    }

    /// Emits `OpFAdd`.
    pub fn op_f_add(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FAdd, result_type, a, b)
    }

    /// Emits `OpISub`.
    pub fn op_i_sub(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::ISub, result_type, a, b)
    }

    /// Emits `OpFSub`.
    pub fn op_f_sub(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FSub, result_type, a, b)
    }

    /// Emits `OpIMul`.
    pub fn op_i_mul(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::IMul, result_type, a, b)
    }

    /// Emits `OpFMul`.
    pub fn op_f_mul(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FMul, result_type, a, b)
    }

    /// Emits `OpUDiv`.
    pub fn op_u_div(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::UDiv, result_type, a, b)
    }

    /// Emits `OpSDiv`.
    pub fn op_s_div(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::SDiv, result_type, a, b)
    }

    /// Emits `OpFDiv`.
    pub fn op_f_div(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::FDiv, result_type, a, b)
    }

    /// Emits `OpUMod`.
    pub fn op_u_mod(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::UMod, result_type, a, b)
    }

    /// Emits `OpIAddCarry`.
    pub fn op_i_add_carry(&mut self, result_type: Id, a: Id, b: Id) -> Id {
        self.emit_binary(spv::Op::IAddCarry, result_type, a, b)
    }

    /// Emits `OpVectorTimesScalar`.
    pub fn op_vector_times_scalar(&mut self, result_type: Id, vector: Id, scalar: Id) -> Id {
        self.emit_binary(spv::Op::VectorTimesScalar, result_type, vector, scalar)
    }

    // -------------------------------------------------------------------------
    // GLSL.std.450 Extended Instructions
    // -------------------------------------------------------------------------

    fn get_glsl_std_450(&mut self) -> Id {
        if let Some(id) = self.glsl_std_450 {
            return id;
        }
        let (idx, id) =
            self.ext_inst_imports.begin_op_id(spv::Op::ExtInstImport, None, &mut self.bound);
        push_string(&mut self.ext_inst_imports.words, "GLSL.std.450");
        self.ext_inst_imports.finish_op(idx);
        self.glsl_std_450 = Some(id);
        id
    }

    /// Emits `OpExtInst`.
    pub fn op_ext_inst(
        &mut self,
        result_type: Id,
        set: Id,
        instruction: u32,
        operands: &[Id],
    ) -> Id {
        let (idx, id) = self.code.begin_op_id(spv::Op::ExtInst, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, set);
        self.code.words.push(instruction);
        for &op in operands {
            push_id(&mut self.code.words, op);
        }
        self.code.finish_op(idx);
        id
    }

    fn glsl_unary(&mut self, op: u32, result_type: Id, x: Id) -> Id {
        let set = self.get_glsl_std_450();
        self.op_ext_inst(result_type, set, op, &[x])
    }

    fn glsl_binary(&mut self, op: u32, result_type: Id, x: Id, y: Id) -> Id {
        let set = self.get_glsl_std_450();
        self.op_ext_inst(result_type, set, op, &[x, y])
    }

    fn glsl_ternary(&mut self, op: u32, result_type: Id, x: Id, y: Id, z: Id) -> Id {
        let set = self.get_glsl_std_450();
        self.op_ext_inst(result_type, set, op, &[x, y, z])
    }

    /// Emits `GLSL.std.450 FAbs`.
    pub fn op_f_abs(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::FABS, result_type, x)
    }

    /// Emits `GLSL.std.450 SAbs`.
    pub fn op_s_abs(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::SABS, result_type, x)
    }

    /// Emits `GLSL.std.450 RoundEven`.
    pub fn op_round_even(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::ROUND_EVEN, result_type, x)
    }

    /// Emits `GLSL.std.450 Trunc`.
    pub fn op_trunc(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::TRUNC, result_type, x)
    }

    /// Emits `GLSL.std.450 Floor`.
    pub fn op_floor(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::FLOOR, result_type, x)
    }

    /// Emits `GLSL.std.450 Ceil`.
    pub fn op_ceil(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::CEIL, result_type, x)
    }

    /// Emits `GLSL.std.450 Sin`.
    pub fn op_sin(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::SIN, result_type, x)
    }

    /// Emits `GLSL.std.450 Cos`.
    pub fn op_cos(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::COS, result_type, x)
    }

    /// Emits `GLSL.std.450 Exp2`.
    pub fn op_exp2(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::EXP2, result_type, x)
    }

    /// Emits `GLSL.std.450 Log2`.
    pub fn op_log2(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::LOG2, result_type, x)
    }

    /// Emits `GLSL.std.450 Sqrt`.
    pub fn op_sqrt(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::SQRT, result_type, x)
    }

    /// Emits `GLSL.std.450 InverseSqrt`.
    pub fn op_inverse_sqrt(&mut self, result_type: Id, x: Id) -> Id {
        self.glsl_unary(spv::glsl450::INVERSE_SQRT, result_type, x)
    }

    /// Emits `GLSL.std.450 UMin`.
    pub fn op_u_min(&mut self, result_type: Id, x: Id, y: Id) -> Id {
        self.glsl_binary(spv::glsl450::UMIN, result_type, x, y)
    }

    /// Emits `GLSL.std.450 SMin`.
    pub fn op_s_min(&mut self, result_type: Id, x: Id, y: Id) -> Id {
        self.glsl_binary(spv::glsl450::SMIN, result_type, x, y)
    }

    /// Emits `GLSL.std.450 NMin`.
    pub fn op_n_min(&mut self, result_type: Id, x: Id, y: Id) -> Id {
        self.glsl_binary(spv::glsl450::NMIN, result_type, x, y)
    }

    /// Emits `GLSL.std.450 UMax`.
    pub fn op_u_max(&mut self, result_type: Id, x: Id, y: Id) -> Id {
        self.glsl_binary(spv::glsl450::UMAX, result_type, x, y)
    }

    /// Emits `GLSL.std.450 SMax`.
    pub fn op_s_max(&mut self, result_type: Id, x: Id, y: Id) -> Id {
        self.glsl_binary(spv::glsl450::SMAX, result_type, x, y)
    }

    /// Emits `GLSL.std.450 NMax`.
    pub fn op_n_max(&mut self, result_type: Id, x: Id, y: Id) -> Id {
        self.glsl_binary(spv::glsl450::NMAX, result_type, x, y)
    }

    /// Emits `GLSL.std.450 UClamp`.
    pub fn op_u_clamp(&mut self, result_type: Id, x: Id, min_val: Id, max_val: Id) -> Id {
        self.glsl_ternary(spv::glsl450::UCLAMP, result_type, x, min_val, max_val)
    }

    /// Emits `GLSL.std.450 SClamp`.
    pub fn op_s_clamp(&mut self, result_type: Id, x: Id, min_val: Id, max_val: Id) -> Id {
        self.glsl_ternary(spv::glsl450::SCLAMP, result_type, x, min_val, max_val)
    }

    /// Emits `GLSL.std.450 Fma`.
    pub fn op_fma(&mut self, result_type: Id, a: Id, b: Id, c: Id) -> Id {
        self.glsl_ternary(spv::glsl450::FMA, result_type, a, b, c)
    }

    /// Emits `GLSL.std.450 PackHalf2x16`.
    pub fn op_pack_half_2x16(&mut self, result_type: Id, v: Id) -> Id {
        self.glsl_unary(spv::glsl450::PACK_HALF_2X16, result_type, v)
    }

    /// Emits `GLSL.std.450 UnpackHalf2x16`.
    pub fn op_unpack_half_2x16(&mut self, result_type: Id, v: Id) -> Id {
        self.glsl_unary(spv::glsl450::UNPACK_HALF_2X16, result_type, v)
    }

    /// Emits `GLSL.std.450 FindSMsb`.
    pub fn op_find_s_msb(&mut self, result_type: Id, value: Id) -> Id {
        self.glsl_unary(spv::glsl450::FIND_SMSB, result_type, value)
    }

    /// Emits `GLSL.std.450 FindUMsb`.
    pub fn op_find_u_msb(&mut self, result_type: Id, value: Id) -> Id {
        self.glsl_unary(spv::glsl450::FIND_UMSB, result_type, value)
    }

    // -------------------------------------------------------------------------
    // Derivatives
    // -------------------------------------------------------------------------

    /// Emits `OpDPdxFine`.
    pub fn op_d_pdx_fine(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::DPdxFine, result_type, operand)
    }

    /// Emits `OpDPdyFine`.
    pub fn op_d_pdy_fine(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::DPdyFine, result_type, operand)
    }

    /// Emits `OpDPdxCoarse`.
    pub fn op_d_pdx_coarse(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::DPdxCoarse, result_type, operand)
    }

    /// Emits `OpDPdyCoarse`.
    pub fn op_d_pdy_coarse(&mut self, result_type: Id, operand: Id) -> Id {
        self.emit_unary(spv::Op::DPdyCoarse, result_type, operand)
    }

    // -------------------------------------------------------------------------
    // Images
    // -------------------------------------------------------------------------

    fn emit_image_op(
        &mut self,
        op: spv::Op,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        extra: Option<Id>,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        let (idx, id) = self.code.begin_op_id(op, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, sampled_image);
        push_id(&mut self.code.words, coordinate);
        if let Some(ex) = extra {
            push_id(&mut self.code.words, ex);
        }
        if let Some(mask) = image_operands {
            self.code.words.push(mask);
        }
        for &o in operands {
            push_id(&mut self.code.words, o);
        }
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpImageSampleImplicitLod`.
    pub fn op_image_sample_implicit_lod(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSampleImplicitLod,
            result_type,
            sampled_image,
            coordinate,
            None,
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageSampleExplicitLod`.
    pub fn op_image_sample_explicit_lod(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        image_operands: u32,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSampleExplicitLod,
            result_type,
            sampled_image,
            coordinate,
            None,
            Some(image_operands),
            operands,
        )
    }

    /// Emits `OpImageSampleDrefImplicitLod`.
    pub fn op_image_sample_dref_implicit_lod(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        dref: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSampleDrefImplicitLod,
            result_type,
            sampled_image,
            coordinate,
            Some(dref),
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageSampleDrefExplicitLod`.
    pub fn op_image_sample_dref_explicit_lod(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        dref: Id,
        image_operands: u32,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSampleDrefExplicitLod,
            result_type,
            sampled_image,
            coordinate,
            Some(dref),
            Some(image_operands),
            operands,
        )
    }

    /// Emits `OpImageFetch`.
    pub fn op_image_fetch(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageFetch,
            result_type,
            sampled_image,
            coordinate,
            None,
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageGather`.
    pub fn op_image_gather(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        component: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageGather,
            result_type,
            sampled_image,
            coordinate,
            Some(component),
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageDrefGather`.
    pub fn op_image_dref_gather(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        dref: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageDrefGather,
            result_type,
            sampled_image,
            coordinate,
            Some(dref),
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageRead`.
    pub fn op_image_read(
        &mut self,
        result_type: Id,
        image: Id,
        coordinate: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageRead,
            result_type,
            image,
            coordinate,
            None,
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageWrite`.
    pub fn op_image_write(
        &mut self,
        image: Id,
        coordinate: Id,
        texel: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) {
        let idx = self.code.begin_op(spv::Op::ImageWrite);
        push_id(&mut self.code.words, image);
        push_id(&mut self.code.words, coordinate);
        push_id(&mut self.code.words, texel);
        if let Some(mask) = image_operands {
            self.code.words.push(mask);
        }
        for &o in operands {
            push_id(&mut self.code.words, o);
        }
        self.code.finish_op(idx);
    }

    /// Emits `OpImage`.
    pub fn op_image(&mut self, result_type: Id, sampled_image: Id) -> Id {
        self.emit_unary(spv::Op::Image, result_type, sampled_image)
    }

    /// Emits `OpImageQuerySizeLod`.
    pub fn op_image_query_size_lod(&mut self, result_type: Id, image: Id, lod: Id) -> Id {
        self.emit_binary(spv::Op::ImageQuerySizeLod, result_type, image, lod)
    }

    /// Emits `OpImageQuerySize`.
    pub fn op_image_query_size(&mut self, result_type: Id, image: Id) -> Id {
        self.emit_unary(spv::Op::ImageQuerySize, result_type, image)
    }

    /// Emits `OpImageQueryLod`.
    pub fn op_image_query_lod(&mut self, result_type: Id, image: Id, coordinate: Id) -> Id {
        self.emit_binary(spv::Op::ImageQueryLod, result_type, image, coordinate)
    }

    /// Emits `OpImageQueryLevels`.
    pub fn op_image_query_levels(&mut self, result_type: Id, image: Id) -> Id {
        self.emit_unary(spv::Op::ImageQueryLevels, result_type, image)
    }

    /// Emits `OpImageSparseSampleImplicitLod`.
    pub fn op_image_sparse_sample_implicit_lod(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSparseSampleImplicitLod,
            result_type,
            sampled_image,
            coordinate,
            None,
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageSparseSampleExplicitLod`.
    pub fn op_image_sparse_sample_explicit_lod(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        image_operands: u32,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSparseSampleExplicitLod,
            result_type,
            sampled_image,
            coordinate,
            None,
            Some(image_operands),
            operands,
        )
    }

    /// Emits `OpImageSparseSampleDrefImplicitLod`.
    pub fn op_image_sparse_sample_dref_implicit_lod(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        dref: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSparseSampleDrefImplicitLod,
            result_type,
            sampled_image,
            coordinate,
            Some(dref),
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageSparseSampleDrefExplicitLod`.
    pub fn op_image_sparse_sample_dref_explicit_lod(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        dref: Id,
        image_operands: u32,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSparseSampleDrefExplicitLod,
            result_type,
            sampled_image,
            coordinate,
            Some(dref),
            Some(image_operands),
            operands,
        )
    }

    /// Emits `OpImageSparseFetch`.
    pub fn op_image_sparse_fetch(
        &mut self,
        result_type: Id,
        image: Id,
        coordinate: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSparseFetch,
            result_type,
            image,
            coordinate,
            None,
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageSparseGather`.
    pub fn op_image_sparse_gather(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        component: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSparseGather,
            result_type,
            sampled_image,
            coordinate,
            Some(component),
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageSparseDrefGather`.
    pub fn op_image_sparse_dref_gather(
        &mut self,
        result_type: Id,
        sampled_image: Id,
        coordinate: Id,
        dref: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSparseDrefGather,
            result_type,
            sampled_image,
            coordinate,
            Some(dref),
            image_operands,
            operands,
        )
    }

    /// Emits `OpImageSparseTexelsResident`.
    pub fn op_image_sparse_texels_resident(&mut self, result_type: Id, resident_code: Id) -> Id {
        self.emit_unary(spv::Op::ImageSparseTexelsResident, result_type, resident_code)
    }

    /// Emits `OpImageSparseRead`.
    pub fn op_image_sparse_read(
        &mut self,
        result_type: Id,
        image: Id,
        coordinate: Id,
        image_operands: Option<u32>,
        operands: &[Id],
    ) -> Id {
        self.emit_image_op(
            spv::Op::ImageSparseRead,
            result_type,
            image,
            coordinate,
            None,
            image_operands,
            operands,
        )
    }

    // -------------------------------------------------------------------------
    // Group Non-Uniform Operations
    // -------------------------------------------------------------------------

    /// Emits `OpGroupNonUniformBroadcast`.
    pub fn op_group_non_uniform_broadcast(
        &mut self,
        result_type: Id,
        scope: Id,
        value: Id,
        id: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::GroupNonUniformBroadcast, result_type, scope, value, id)
    }

    /// Emits `OpGroupNonUniformShuffle`.
    pub fn op_group_non_uniform_shuffle(
        &mut self,
        result_type: Id,
        scope: Id,
        value: Id,
        id: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::GroupNonUniformShuffle, result_type, scope, value, id)
    }

    /// Emits `OpGroupNonUniformShuffleXor`.
    pub fn op_group_non_uniform_shuffle_xor(
        &mut self,
        result_type: Id,
        scope: Id,
        value: Id,
        mask: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::GroupNonUniformShuffleXor, result_type, scope, value, mask)
    }

    /// Emits `OpGroupNonUniformShuffleUp`.
    pub fn op_group_non_uniform_shuffle_up(
        &mut self,
        result_type: Id,
        scope: Id,
        value: Id,
        delta: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::GroupNonUniformShuffleUp, result_type, scope, value, delta)
    }

    /// Emits `OpGroupNonUniformShuffleDown`.
    pub fn op_group_non_uniform_shuffle_down(
        &mut self,
        result_type: Id,
        scope: Id,
        value: Id,
        delta: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::GroupNonUniformShuffleDown, result_type, scope, value, delta)
    }

    /// Emits `OpGroupNonUniformAll`.
    pub fn op_group_non_uniform_all(&mut self, result_type: Id, scope: Id, predicate: Id) -> Id {
        self.emit_binary(spv::Op::GroupNonUniformAll, result_type, scope, predicate)
    }

    /// Emits `OpGroupNonUniformAny`.
    pub fn op_group_non_uniform_any(&mut self, result_type: Id, scope: Id, predicate: Id) -> Id {
        self.emit_binary(spv::Op::GroupNonUniformAny, result_type, scope, predicate)
    }

    /// Emits `OpGroupNonUniformAllEqual`.
    pub fn op_group_non_uniform_all_equal(&mut self, result_type: Id, scope: Id, value: Id) -> Id {
        self.emit_binary(spv::Op::GroupNonUniformAllEqual, result_type, scope, value)
    }

    /// Emits `OpGroupNonUniformBallot`.
    pub fn op_group_non_uniform_ballot(&mut self, result_type: Id, scope: Id, predicate: Id) -> Id {
        self.emit_binary(spv::Op::GroupNonUniformBallot, result_type, scope, predicate)
    }

    /// Emits `OpGroupNonUniformQuadBroadcast`.
    pub fn op_group_non_uniform_quad_broadcast(
        &mut self,
        result_type: Id,
        scope: Id,
        value: Id,
        index: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::GroupNonUniformQuadBroadcast, result_type, scope, value, index)
    }

    /// Emits `OpGroupNonUniformQuadSwap`.
    pub fn op_group_non_uniform_quad_swap(
        &mut self,
        result_type: Id,
        scope: Id,
        value: Id,
        direction: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::GroupNonUniformQuadSwap, result_type, scope, value, direction)
    }

    // -------------------------------------------------------------------------
    // Atomics
    // -------------------------------------------------------------------------

    /// Emits `OpAtomicLoad`.
    pub fn op_atomic_load(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
    ) -> Id {
        self.emit_ternary(spv::Op::AtomicLoad, result_type, pointer, memory, semantics)
    }

    /// Emits `OpAtomicExchange`.
    pub fn op_atomic_exchange(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
        value: Id,
    ) -> Id {
        self.emit_atomic_rmw(
            spv::Op::AtomicExchange,
            result_type,
            pointer,
            memory,
            semantics,
            value,
        )
    }

    /// Emits `OpAtomicCompareExchange`.
    #[allow(clippy::too_many_arguments)]
    pub fn op_atomic_compare_exchange(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        equal: Id,
        unequal: Id,
        value: Id,
        comparator: Id,
    ) -> Id {
        let (idx, id) = self.code.begin_op_id(
            spv::Op::AtomicCompareExchange,
            Some(result_type),
            &mut self.bound,
        );
        push_id(&mut self.code.words, pointer);
        push_id(&mut self.code.words, memory);
        push_id(&mut self.code.words, equal);
        push_id(&mut self.code.words, unequal);
        push_id(&mut self.code.words, value);
        push_id(&mut self.code.words, comparator);
        self.code.finish_op(idx);
        id
    }

    /// Emits `OpAtomicIAdd`.
    pub fn op_atomic_i_add(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
        value: Id,
    ) -> Id {
        self.emit_atomic_rmw(spv::Op::AtomicIAdd, result_type, pointer, memory, semantics, value)
    }

    /// Emits `OpAtomicSMin`.
    pub fn op_atomic_s_min(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
        value: Id,
    ) -> Id {
        self.emit_atomic_rmw(spv::Op::AtomicSMin, result_type, pointer, memory, semantics, value)
    }

    /// Emits `OpAtomicUMin`.
    pub fn op_atomic_u_min(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
        value: Id,
    ) -> Id {
        self.emit_atomic_rmw(spv::Op::AtomicUMin, result_type, pointer, memory, semantics, value)
    }

    /// Emits `OpAtomicSMax`.
    pub fn op_atomic_s_max(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
        value: Id,
    ) -> Id {
        self.emit_atomic_rmw(spv::Op::AtomicSMax, result_type, pointer, memory, semantics, value)
    }

    /// Emits `OpAtomicUMax`.
    pub fn op_atomic_u_max(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
        value: Id,
    ) -> Id {
        self.emit_atomic_rmw(spv::Op::AtomicUMax, result_type, pointer, memory, semantics, value)
    }

    /// Emits `OpAtomicAnd`.
    pub fn op_atomic_and(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
        value: Id,
    ) -> Id {
        self.emit_atomic_rmw(spv::Op::AtomicAnd, result_type, pointer, memory, semantics, value)
    }

    /// Emits `OpAtomicOr`.
    pub fn op_atomic_or(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
        value: Id,
    ) -> Id {
        self.emit_atomic_rmw(spv::Op::AtomicOr, result_type, pointer, memory, semantics, value)
    }

    /// Emits `OpAtomicXor`.
    pub fn op_atomic_xor(
        &mut self,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
        value: Id,
    ) -> Id {
        self.emit_atomic_rmw(spv::Op::AtomicXor, result_type, pointer, memory, semantics, value)
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    fn emit_unary(&mut self, op: spv::Op, result_type: Id, a: Id) -> Id {
        let (idx, id) = self.code.begin_op_id(op, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, a);
        self.code.finish_op(idx);
        id
    }

    fn emit_binary(&mut self, op: spv::Op, result_type: Id, a: Id, b: Id) -> Id {
        let (idx, id) = self.code.begin_op_id(op, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, a);
        push_id(&mut self.code.words, b);
        self.code.finish_op(idx);
        id
    }

    fn emit_ternary(&mut self, op: spv::Op, result_type: Id, a: Id, b: Id, c: Id) -> Id {
        let (idx, id) = self.code.begin_op_id(op, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, a);
        push_id(&mut self.code.words, b);
        push_id(&mut self.code.words, c);
        self.code.finish_op(idx);
        id
    }

    fn emit_atomic_rmw(
        &mut self,
        op: spv::Op,
        result_type: Id,
        pointer: Id,
        memory: Id,
        semantics: Id,
        value: Id,
    ) -> Id {
        let (idx, id) = self.code.begin_op_id(op, Some(result_type), &mut self.bound);
        push_id(&mut self.code.words, pointer);
        push_id(&mut self.code.words, memory);
        push_id(&mut self.code.words, semantics);
        push_id(&mut self.code.words, value);
        self.code.finish_op(idx);
        id
    }
}
