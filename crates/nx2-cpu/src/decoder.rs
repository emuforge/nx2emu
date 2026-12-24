//! The one table of A64 instructions, for the interpreter and the recompiler.
//!
//! Each row has an operation and the bit patterns that are it: `0` and `1` are fixed, and any other letter is a field.
//! A pattern after `except` takes encodings out that the architecture leaves unallocated. No word matches two rows, so the
//! order of the rows means nothing. The patterns follow dynarmic's table and the Arm manual's encoding index.
//!
//! What the processor has here is Armv8.2 with half precision, dot product, the crypto extension, LDAPR, pointer
//! authentication and flag manipulation, and memory tagging as in the base. Encodings that only EL1 may use are not in
//! the table.

use std::sync::LazyLock;

/// Bits that are fixed in a pattern, and their values.
#[derive(Clone, Copy, Debug)]
struct Pattern {
    mask: u32,
    value: u32,
}

impl Pattern {
    const fn new(text: &str) -> Self {
        let text = text.as_bytes();
        assert!(text.len() == 32, "a pattern has 32 places");
        let (mut mask, mut value, mut n) = (0, 0, 0);
        while n < 32 {
            mask = mask << 1 | (text[n] == b'0' || text[n] == b'1') as u32;
            value = value << 1 | (text[n] == b'1') as u32;
            n += 1;
        }
        Self { mask, value }
    }

    const fn matches(self, word: u32) -> bool {
        word & self.mask == self.value
    }
}

struct Row {
    op: Op,
    patterns: &'static [Pattern],
    except: &'static [Pattern],
}

impl Row {
    fn matches(&self, word: u32) -> bool {
        self.patterns.iter().any(|p| p.matches(word))
            && !self.except.iter().any(|p| p.matches(word))
    }
}

macro_rules! table {
    ($($(#[$doc:meta])* $op:ident $($pattern:literal)+ $(except $($except:literal)+)?;)*) => {
        /// An operation: what a word does, apart from its operands.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u16)]
        #[expect(missing_docs, reason = "named after their instructions in the Arm manual")]
        pub enum Op { $($(#[$doc])* $op),* }

        static ROWS: &[Row] = &[$(Row {
            op: Op::$op,
            patterns: &[$(Pattern::new($pattern)),+],
            except: &[$($(Pattern::new($except)),+)?],
        }),*];
    };
}

table! {
    // Data processing with an immediate.
    Adr "pii10000iiiiiiiiiiiiiiiiiiiddddd";
    AddSubImm "zoS100010siiiiiiiiiiiinnnnnddddd";
    LogicImm "zoo100100Nrrrrrrssssssnnnnnddddd"
        except "0--1001001----------------------" "---1001001------111111----------"
        "---1001000------011111----------" "---1001000------101111----------"
        "---1001000------110111----------" "---1001000------111011----------"
        "---1001000------111101----------" "---1001000------11111-----------";
    MovWide "zoo100101hhiiiiiiiiiiiiiiiiddddd"
        except "-01100101-----------------------" "0--1001011----------------------";
    Bitfield "0oo10011000rrrrr0sssssnnnnnddddd" "1oo1001101rrrrrrssssssnnnnnddddd"
        except "-11100110-----------------------";
    Extr "00010011100mmmmm0sssssnnnnnddddd" "10010011110mmmmmssssssnnnnnddddd";

    // Branches and exceptions.
    B "o00101iiiiiiiiiiiiiiiiiiiiiiiiii";
    BCond "01010100iiiiiiiiiiiiiiiiiii0cccc";
    Cbz "z011010oiiiiiiiiiiiiiiiiiiittttt";
    Tbz "b011011obbbbbiiiiiiiiiiiiiittttt";
    /// BR, BLR and RET, and those with pointer authentication.
    BranchReg "1101011000011111000000nnnnn00000" "1101011000111111000000nnnnn00000"
        "1101011001011111000000nnnnn00000" "110101100001111100001Mnnnnn11111"
        "110101100011111100001Mnnnnn11111" "110101110001111100001Mnnnnnmmmmm"
        "110101110011111100001Mnnnnnmmmmm" "110101100101111100001M1111111111";
    Svc "11010100000iiiiiiiiiiiiiiii00001";
    Brk "11010100001iiiiiiiiiiiiiiii00000";

    // System.
    /// NOP, YIELD, BTI and the rest, with the forms of pointer authentication that are hints.
    Hint "11010101000000110010MMMMooo11111";
    Clrex "11010101000000110011MMMM01011111";
    /// DSB, DMB, ISB and SB.
    Barrier "11010101000000110011MMMM10o11111" "11010101000000110011MMMM11011111"
        "11010101000000110011000011111111";
    Cfinv "11010101000000000100000000011111";
    Xaflag "11010101000000000100000000111111";
    Axflag "11010101000000000100000001011111";
    DcZva "110101010000101101110100001ttttt";
    /// DC CVAC, CVAU, CVAP, CVADP and CIVAC.
    DcClean "110101010000101101111010001ttttt" "110101010000101101111011001ttttt"
        "110101010000101101111100001ttttt" "110101010000101101111101001ttttt"
        "110101010000101101111110001ttttt";
    IcIvau "110101010000101101110101001ttttt";
    Msr "110101010001poooNNNNMMMMooottttt";
    Mrs "110101010011poooNNNNMMMMooottttt";

    // Data processing with registers.
    LogicShift "zoo01010ssNmmmmmiiiiiinnnnnddddd" except "0--01010--------1---------------";
    AddSubShift "zoS01011ss0mmmmmiiiiiinnnnnddddd"
        except "---0101111----------------------" "0--01011--------1---------------";
    AddSubExt "zoS01011001mmmmmxxxiiinnnnnddddd"
        except "---01011001--------101----------" "---01011001--------11-----------";
    AdcSbc "zoS11010000mmmmm000000nnnnnddddd";
    Rmif "10111010000iiiiii00001nnnnn0IIII";
    Setf "00111010000000000s0010nnnnn01101";
    CondCmp "zo111010010mmmmmccccI0nnnnn0ffff";
    CondSel "zo011010100mmmmmcccc0onnnnnddddd";
    Div "z0011010110mmmmm00001onnnnnddddd";
    ShiftReg "z0011010110mmmmm0010oonnnnnddddd";
    Crc32 "z0011010110mmmmm010czznnnnnddddd"
        except "10011010110-----010-0-----------" "10011010110-----010-10----------"
        "00011010110-----010-11----------";
    Rbit "z101101011000000000000nnnnnddddd";
    /// REV16, REV32 and REV.
    Rev "z101101011000000000001nnnnnddddd" "z101101011000000000010nnnnnddddd"
        "1101101011000000000011nnnnnddddd";
    Clz "z101101011000000000100nnnnnddddd";
    Cls "z101101011000000000101nnnnnddddd";
    /// PACIA and AUTIA with their other keys, and XPACI and XPACD.
    Pac "1101101011000001000ooonnnnnddddd" "1101101011000001001ooo11111ddddd"
        "110110101100000101000D11111ddddd";
    Pacga "10011010110mmmmm001100nnnnnddddd";
    Madd "z0011011000mmmmmoaaaaannnnnddddd";
    MaddLong "10011011u01mmmmmoaaaaannnnnddddd";
    MulHigh "10011011u10mmmmm011111nnnnnddddd";

    // Memory tagging.
    /// ADDG and SUBG.
    AddgSubg "1o01000110iiiiii00ttttnnnnnddddd";
    Irg "10011010110mmmmm000100nnnnnddddd";
    Gmi "10011010110mmmmm000101nnnnnddddd";
    Subp "10S11010110mmmmm000000nnnnnddddd" except "111-----------------------------";
    /// STG, STZG, ST2G and STZ2G.
    Stg "11011001oo1iiiiiiiiixxnnnnnttttt" except "11011001--1---------00----------";
    Ldg "11011001011iiiiiiiii00nnnnnttttt";
    Stgp "0110100xx0iiiiiiiuuuuunnnnnttttt" except "0110100000----------------------";

    // Loads and stores.
    /// LDXR and LDAXR.
    Ldxr "zz00100001011111o11111nnnnnttttt";
    Stxr "zz001000000ssssso11111nnnnnttttt";
    Ldxp "1z00100001111111ouuuuunnnnnttttt";
    Stxp "1z001000001sssssouuuuunnnnnttttt";
    /// LDAR, LDLAR and LDAPR.
    Ldar "zz00100011011111o11111nnnnnttttt" "zz11100010111111110000nnnnnttttt";
    /// STLR and STLLR.
    Stlr "zz00100010011111o11111nnnnnttttt";
    Cas "zz0010001L1ssssso11111nnnnnttttt";
    Casp "0z0010000L1ssss0o11111nnnnntttt0";
    /// LDADD, LDCLR, LDEOR, LDSET, LDSMAX, LDSMIN, LDUMAX, LDUMIN and SWP.
    AtomicOp "zz111000AR1sssss0ooo00nnnnnttttt" "zz111000AR1sssss100000nnnnnttttt";
    /// LDRAA and LDRAB.
    Ldra "11111000MS1iiiiiiiiiW1nnnnnttttt";
    /// LDR and LDRSW.
    LdrLit "0z011000iiiiiiiiiiiiiiiiiiittttt" "10011000iiiiiiiiiiiiiiiiiiittttt";
    LdrLitSimd "oo011100iiiiiiiiiiiiiiiiiiittttt" except "11011100------------------------";
    /// PRFM in its forms.
    Prfm "11011000iiiiiiiiiiiiiiiiiiittttt" "11111000100iiiiiiiii00nnnnnttttt"
        "11111000101mmmmmx1xS10nnnnnttttt" "1111100110iiiiiiiiiiiinnnnnttttt";
    /// LDP, STP, LDPSW, LDNP and STNP.
    Pair "z010100ppLiiiiiiiuuuuunnnnnttttt" "0110100pp1iiiiiiiuuuuunnnnnttttt"
        except "0110100001----------------------";
    PairSimd "oo10110ppLiiiiiiiuuuuunnnnnttttt" except "1110110-------------------------";
    /// LDUR, STUR, LDTR and STTR.
    LdStUnscaled "zz111000oo0iiiiiiiiio0nnnnnttttt"
        except "1-11100011----------------------" "1111100010----------------------";
    /// The address changes before (bit 11) or after the access.
    LdStIndexed "zz111000oo0iiiiiiiiip1nnnnnttttt"
        except "1-11100011----------------------" "1111100010----------------------";
    LdStReg "zz111000oo1mmmmmx1xS10nnnnnttttt"
        except "1-11100011----------------------" "1111100010----------------------";
    LdStUnsigned "zz111001ooiiiiiiiiiiiinnnnnttttt"
        except "1-11100111----------------------" "1111100110----------------------";
    LdStSimdUnscaled "zz111100oo0iiiiiiiii00nnnnnttttt"
        except "1-1111001-----------------------" "-11111001-----------------------";
    LdStSimdIndexed "zz111100oo0iiiiiiiiip1nnnnnttttt"
        except "1-1111001-----------------------" "-11111001-----------------------";
    LdStSimdReg "zz111100oo1mmmmmx1xS10nnnnnttttt"
        except "1-1111001-----------------------" "-11111001-----------------------";
    LdStSimdUnsigned "zz111101ooiiiiiiiiiiiinnnnnttttt"
        except "1-1111011-----------------------" "-11111011-----------------------";
    /// LD1 to LD4 and ST1 to ST4 of whole registers.
    Structures "0Q0011000L00000000o0zznnnnnttttt" "0Q0011000L00000001o0zznnnnnttttt"
        "0Q0011000L0000000111zznnnnnttttt" "0Q0011000L00000010o0zznnnnnttttt"
        "0Q0011001L0mmmmm00o0zznnnnnttttt" "0Q0011001L0mmmmm01o0zznnnnnttttt"
        "0Q0011001L0mmmmm0111zznnnnnttttt" "0Q0011001L0mmmmm10o0zznnnnnttttt"
        except "00001100--------0-0011----------" "00001100--------100011----------";
    /// LD1 to LD4 and ST1 to ST4 of one element, and LD1R to LD4R.
    StructureElement "0Q0011010LR00000oooSzznnnnnttttt" "0Q0011011LRmmmmmoooSzznnnnnttttt"
        except "--001101--------01---1----------" "--001101--------10--1-----------"
        "--001101--------10-101----------" "--001101-0------11--------------"
        "--001101--------11-1------------";

    // Scalar floating point.
    FmovReg "00011110yy100000010000nnnnnddddd" except "--------10----------------------";
    FabsScalar "00011110yy100000110000nnnnnddddd" except "--------10----------------------";
    FnegScalar "00011110yy100001010000nnnnnddddd" except "--------10----------------------";
    FsqrtScalar "00011110yy100001110000nnnnnddddd" except "--------10----------------------";
    Fcvt "00011110yy10001oo10000nnnnnddddd"
        except "--------10----------------------" "---------------10---------------"
        "--------00-----00---------------" "--------01-----01---------------"
        "--------11-----11---------------";
    /// FRINTN, FRINTP, FRINTM, FRINTZ, FRINTA, FRINTX and FRINTI.
    FrintScalar "00011110yy1001ooo10000nnnnnddddd"
        except "--------10----------------------" "--------------101---------------";
    FmulScalar "00011110yy1mmmmm000010nnnnnddddd" except "--------10----------------------";
    FdivScalar "00011110yy1mmmmm000110nnnnnddddd" except "--------10----------------------";
    FaddScalar "00011110yy1mmmmm001010nnnnnddddd" except "--------10----------------------";
    FsubScalar "00011110yy1mmmmm001110nnnnnddddd" except "--------10----------------------";
    FmaxScalar "00011110yy1mmmmm010010nnnnnddddd" except "--------10----------------------";
    FminScalar "00011110yy1mmmmm010110nnnnnddddd" except "--------10----------------------";
    FmaxnmScalar "00011110yy1mmmmm011010nnnnnddddd" except "--------10----------------------";
    FminnmScalar "00011110yy1mmmmm011110nnnnnddddd" except "--------10----------------------";
    FnmulScalar "00011110yy1mmmmm100010nnnnnddddd" except "--------10----------------------";
    /// FMADD, FMSUB, FNMADD and FNMSUB.
    FmaddScalar "00011111yyommmmmoaaaaannnnnddddd" except "--------10----------------------";
    /// FCMP and FCMPE, also with zero.
    Fcmp "00011110yy1mmmmm001000nnnnnez000" except "--------10----------------------";
    /// FCCMP and FCCMPE.
    Fccmp "00011110yy1mmmmmcccc01nnnnneffff" except "--------10----------------------";
    Fcsel "00011110yy1mmmmmcccc11nnnnnddddd" except "--------10----------------------";
    FmovImm "00011110yy1iiiiiiii10000000ddddd" except "--------10----------------------";
    /// FCVTNS and the other conversions to integers in a register.
    FcvtInt "z0011110yy1rr00u000000nnnnnddddd" "z0011110yy10010u000000nnnnnddddd"
        except "--------10----------------------";
    /// SCVTF and UCVTF of a register.
    CvtfInt "z0011110yy10001u000000nnnnnddddd" except "--------10----------------------";
    FmovGen "000111100010011o000000nnnnnddddd" "100111100110011o000000nnnnnddddd"
        "z00111101110011o000000nnnnnddddd" "100111101010111o000000nnnnnddddd";
    /// FCVTZS and FCVTZU to fixed point in a register.
    FcvtFixed "z0011110yy01100uppppppnnnnnddddd"
        except "--------10----------------------" "0---------------0---------------";
    /// SCVTF and UCVTF of fixed point in a register.
    CvtfFixed "z0011110yy00001uppppppnnnnnddddd"
        except "--------10----------------------" "0---------------0---------------";

    // Vectors: three registers of the same kind.
    /// SHADD and UHADD. In all that follows, U (bit 29) means unsigned unless the name says otherwise.
    Hadd "0QU01110zz1mmmmm000001nnnnnddddd"
        except "--------11----------------------";
    Qadd "0QU01110zz1mmmmm000011nnnnnddddd" "01U11110zz1mmmmm000011nnnnnddddd"
        except "00-01110111---------------------";
    Rhadd "0QU01110zz1mmmmm000101nnnnnddddd"
        except "--------11----------------------";
    /// AND, BIC, ORR, ORN, EOR, BSL, BIT and BIF.
    Logic "0QU01110oo1mmmmm000111nnnnnddddd";
    Hsub "0QU01110zz1mmmmm001001nnnnnddddd"
        except "--------11----------------------";
    Qsub "0QU01110zz1mmmmm001011nnnnnddddd" "01U11110zz1mmmmm001011nnnnnddddd"
        except "00-01110111---------------------";
    /// CMGT and CMHI.
    Cmgt "0QU01110zz1mmmmm001101nnnnnddddd" "01U11110111mmmmm001101nnnnnddddd"
        except "00-01110111---------------------";
    /// CMGE and CMHS.
    Cmge "0QU01110zz1mmmmm001111nnnnnddddd" "01U11110111mmmmm001111nnnnnddddd"
        except "00-01110111---------------------";
    /// SSHL and USHL.
    Shl "0QU01110zz1mmmmm010001nnnnnddddd" "01U11110111mmmmm010001nnnnnddddd"
        except "00-01110111---------------------";
    Qshl "0QU01110zz1mmmmm010011nnnnnddddd" "01U11110zz1mmmmm010011nnnnnddddd"
        except "00-01110111---------------------";
    Rshl "0QU01110zz1mmmmm010101nnnnnddddd" "01U11110111mmmmm010101nnnnnddddd"
        except "00-01110111---------------------";
    Qrshl "0QU01110zz1mmmmm010111nnnnnddddd" "01U11110zz1mmmmm010111nnnnnddddd"
        except "00-01110111---------------------";
    MaxInt "0QU01110zz1mmmmm011001nnnnnddddd"
        except "--------11----------------------";
    MinInt "0QU01110zz1mmmmm011011nnnnnddddd"
        except "--------11----------------------";
    Abd "0QU01110zz1mmmmm011101nnnnnddddd"
        except "--------11----------------------";
    Aba "0QU01110zz1mmmmm011111nnnnnddddd"
        except "--------11----------------------";
    /// ADD and SUB.
    AddSub "0QU01110zz1mmmmm100001nnnnnddddd" "01U11110111mmmmm100001nnnnnddddd"
        except "00-01110111---------------------";
    /// CMTST and CMEQ.
    CmtstCmeq "0QU01110zz1mmmmm100011nnnnnddddd" "01U11110111mmmmm100011nnnnnddddd"
        except "00-01110111---------------------";
    /// MLA and MLS.
    MlaMls "0QU01110zz1mmmmm100101nnnnnddddd"
        except "--------11----------------------";
    Mul "0Q001110zz1mmmmm100111nnnnnddddd"
        except "--------11----------------------";
    Pmul "0Q101110001mmmmm100111nnnnnddddd";
    MaxPair "0QU01110zz1mmmmm101001nnnnnddddd"
        except "--------11----------------------";
    MinPair "0QU01110zz1mmmmm101011nnnnnddddd"
        except "--------11----------------------";
    /// SQDMULH and SQRDMULH.
    Qdmulh "0QU01110zz1mmmmm101101nnnnnddddd" "01U11110zz1mmmmm101101nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    AddPair "0Q001110zz1mmmmm101111nnnnnddddd"
        except "00-01110111---------------------";
    /// SQRDMLAH and SQRDMLSH.
    Qrdmlah "0Q101110zz0mmmmm1000o1nnnnnddddd" "01111110zz0mmmmm1000o1nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    /// SDOT and UDOT.
    Dot "0QU01110100mmmmm100101nnnnnddddd";
    Fmaxnm "0Q0011100z1mmmmm110001nnnnnddddd" "0Q001110010mmmmm000001nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fminnm "0Q0011101z1mmmmm110001nnnnnddddd" "0Q001110110mmmmm000001nnnnnddddd"
        except "00-01110-11-----11--------------";
    FmaxnmPair "0Q1011100z1mmmmm110001nnnnnddddd" "0Q101110010mmmmm000001nnnnnddddd"
        except "00-01110-11-----11--------------";
    FminnmPair "0Q1011101z1mmmmm110001nnnnnddddd" "0Q101110110mmmmm000001nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fmla "0Q0011100z1mmmmm110011nnnnnddddd" "0Q001110010mmmmm000011nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fmls "0Q0011101z1mmmmm110011nnnnnddddd" "0Q001110110mmmmm000011nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fadd "0Q0011100z1mmmmm110101nnnnnddddd" "0Q001110010mmmmm000101nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fsub "0Q0011101z1mmmmm110101nnnnnddddd" "0Q001110110mmmmm000101nnnnnddddd"
        except "00-01110-11-----11--------------";
    FaddPair "0Q1011100z1mmmmm110101nnnnnddddd" "0Q101110010mmmmm000101nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fabd "0Q1011101z1mmmmm110101nnnnnddddd" "0Q101110110mmmmm000101nnnnnddddd"
        "011111101z1mmmmm110101nnnnnddddd" "01111110110mmmmm000101nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fmulx "0Q0011100z1mmmmm110111nnnnnddddd" "0Q001110010mmmmm000111nnnnnddddd"
        "010111100z1mmmmm110111nnnnnddddd" "01011110010mmmmm000111nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fmul "0Q1011100z1mmmmm110111nnnnnddddd" "0Q101110010mmmmm000111nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fcmeq "0Q0011100z1mmmmm111001nnnnnddddd" "0Q001110010mmmmm001001nnnnnddddd"
        "010111100z1mmmmm111001nnnnnddddd" "01011110010mmmmm001001nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fcmge "0Q1011100z1mmmmm111001nnnnnddddd" "0Q101110010mmmmm001001nnnnnddddd"
        "011111100z1mmmmm111001nnnnnddddd" "01111110010mmmmm001001nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fcmgt "0Q1011101z1mmmmm111001nnnnnddddd" "0Q101110110mmmmm001001nnnnnddddd"
        "011111101z1mmmmm111001nnnnnddddd" "01111110110mmmmm001001nnnnnddddd"
        except "00-01110-11-----11--------------";
    Facge "0Q1011100z1mmmmm111011nnnnnddddd" "0Q101110010mmmmm001011nnnnnddddd"
        "011111100z1mmmmm111011nnnnnddddd" "01111110010mmmmm001011nnnnnddddd"
        except "00-01110-11-----11--------------";
    Facgt "0Q1011101z1mmmmm111011nnnnnddddd" "0Q101110110mmmmm001011nnnnnddddd"
        "011111101z1mmmmm111011nnnnnddddd" "01111110110mmmmm001011nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fmax "0Q0011100z1mmmmm111101nnnnnddddd" "0Q001110010mmmmm001101nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fmin "0Q0011101z1mmmmm111101nnnnnddddd" "0Q001110110mmmmm001101nnnnnddddd"
        except "00-01110-11-----11--------------";
    FmaxPair "0Q1011100z1mmmmm111101nnnnnddddd" "0Q101110010mmmmm001101nnnnnddddd"
        except "00-01110-11-----11--------------";
    FminPair "0Q1011101z1mmmmm111101nnnnnddddd" "0Q101110110mmmmm001101nnnnnddddd"
        except "00-01110-11-----11--------------";
    Frecps "0Q0011100z1mmmmm111111nnnnnddddd" "0Q001110010mmmmm001111nnnnnddddd"
        "010111100z1mmmmm111111nnnnnddddd" "01011110010mmmmm001111nnnnnddddd"
        except "00-01110-11-----11--------------";
    Frsqrts "0Q0011101z1mmmmm111111nnnnnddddd" "0Q001110110mmmmm001111nnnnnddddd"
        "010111101z1mmmmm111111nnnnnddddd" "01011110110mmmmm001111nnnnnddddd"
        except "00-01110-11-----11--------------";
    Fdiv "0Q1011100z1mmmmm111111nnnnnddddd" "0Q101110010mmmmm001111nnnnnddddd"
        except "00-01110-11-----11--------------";

    // Vectors: three registers of different kinds.
    /// SADDL, UADDL, SSUBL and USUBL.
    AddSubLong "0QU01110zz1mmmmm00s000nnnnnddddd"
        except "--------11----------------------";
    /// SADDW, UADDW, SSUBW and USUBW.
    AddSubWide "0QU01110zz1mmmmm00s100nnnnnddddd"
        except "--------11----------------------";
    /// ADDHN and SUBHN, and with U rounded.
    AddSubHighNarrow "0QU01110zz1mmmmm01s000nnnnnddddd"
        except "--------11----------------------";
    /// SABAL, UABAL, SABDL and UABDL.
    AbalAbdl "0QU01110zz1mmmmm01s100nnnnnddddd"
        except "--------11----------------------";
    /// SMLAL, UMLAL, SMLSL and UMLSL.
    MlalMlsl "0QU01110zz1mmmmm10s000nnnnnddddd"
        except "--------11----------------------";
    Mull "0QU01110zz1mmmmm110000nnnnnddddd"
        except "--------11----------------------";
    /// SQDMLAL and SQDMLSL.
    Qdmlal "0Q001110zz1mmmmm10s100nnnnnddddd" "01011110zz1mmmmm10s100nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    Qdmull "0Q001110zz1mmmmm110100nnnnnddddd" "01011110zz1mmmmm110100nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    Pmull "0Q001110001mmmmm111000nnnnnddddd" "0Q001110111mmmmm111000nnnnnddddd";

    // Vectors: two registers.
    Rev64 "0Q001110zz100000000010nnnnnddddd"
        except "--------11----------------------";
    Rev32Vector "0Q1011100z100000000010nnnnnddddd";
    Rev16Vector "0Q00111000100000000110nnnnnddddd";
    /// SADDLP and UADDLP.
    AddLongPair "0QU01110zz100000001010nnnnnddddd"
        except "--------11----------------------";
    /// SADALP and UADALP.
    AdalpPair "0QU01110zz100000011010nnnnnddddd"
        except "--------11----------------------";
    /// SUQADD and USQADD.
    QaddOther "0QU01110zz100000001110nnnnnddddd" "01U11110zz100000001110nnnnnddddd"
        except "00-0111011----------------------";
    /// CLS and CLZ.
    ClsClz "0QU01110zz100000010010nnnnnddddd"
        except "--------11----------------------";
    Cnt "0Q00111000100000010110nnnnnddddd";
    Not "0Q10111000100000010110nnnnnddddd";
    RbitVector "0Q10111001100000010110nnnnnddddd";
    /// SQABS and SQNEG.
    QabsQneg "0QU01110zz100000011110nnnnnddddd" "01U11110zz100000011110nnnnnddddd"
        except "00-0111011----------------------";
    /// CMGT and CMGE with zero.
    CmgtCmgeZero "0QU01110zz100000100010nnnnnddddd" "01U1111011100000100010nnnnnddddd"
        except "00-0111011----------------------";
    /// CMEQ and CMLE with zero.
    CmeqCmleZero "0QU01110zz100000100110nnnnnddddd" "01U1111011100000100110nnnnnddddd"
        except "00-0111011----------------------";
    CmltZero "0Q001110zz100000101010nnnnnddddd" "0101111011100000101010nnnnnddddd"
        except "00-0111011----------------------";
    /// ABS and NEG.
    AbsNeg "0QU01110zz100000101110nnnnnddddd" "01U1111011100000101110nnnnnddddd"
        except "00-0111011----------------------";
    Xtn "0Q001110zz100001001010nnnnnddddd"
        except "--------11----------------------";
    Qxtun "0Q101110zz100001001010nnnnnddddd" "01111110zz100001001010nnnnnddddd"
        except "--------11----------------------";
    Shll "0Q101110zz100001001110nnnnnddddd"
        except "--------11----------------------";
    /// SQXTN and UQXTN.
    Qxtn "0QU01110zz100001010010nnnnnddddd" "01U11110zz100001010010nnnnnddddd"
        except "--------11----------------------";
    Fcvtn "0Q0011100z100001011010nnnnnddddd";
    Fcvtl "0Q0011100z100001011110nnnnnddddd";
    Fcvtxn "0Q10111001100001011010nnnnnddddd" "0111111001100001011010nnnnnddddd";
    Frintn "0Q0011100z100001100010nnnnnddddd" "0Q00111001111001100010nnnnnddddd"
        except "00-01110-110000-----------------";
    Frintp "0Q0011101z100001100010nnnnnddddd" "0Q00111011111001100010nnnnnddddd"
        except "00-01110-110000-----------------";
    Frintm "0Q0011100z100001100110nnnnnddddd" "0Q00111001111001100110nnnnnddddd"
        except "00-01110-110000-----------------";
    Frintz "0Q0011101z100001100110nnnnnddddd" "0Q00111011111001100110nnnnnddddd"
        except "00-01110-110000-----------------";
    Frinta "0Q1011100z100001100010nnnnnddddd" "0Q10111001111001100010nnnnnddddd"
        except "00-01110-110000-----------------";
    Frintx "0Q1011100z100001100110nnnnnddddd" "0Q10111001111001100110nnnnnddddd"
        except "00-01110-110000-----------------";
    Frinti "0Q1011101z100001100110nnnnnddddd" "0Q10111011111001100110nnnnnddddd"
        except "00-01110-110000-----------------";
    /// FCVTNS and FCVTNU.
    Fcvtns "0QU011100z100001101010nnnnnddddd" "0QU0111001111001101010nnnnnddddd"
        "01U111100z100001101010nnnnnddddd" "01U1111001111001101010nnnnnddddd"
        except "00-01110-110000-----------------";
    /// FCVTPS and FCVTPU.
    Fcvtps "0QU011101z100001101010nnnnnddddd" "0QU0111011111001101010nnnnnddddd"
        "01U111101z100001101010nnnnnddddd" "01U1111011111001101010nnnnnddddd"
        except "00-01110-110000-----------------";
    /// FCVTMS and FCVTMU.
    Fcvtms "0QU011100z100001101110nnnnnddddd" "0QU0111001111001101110nnnnnddddd"
        "01U111100z100001101110nnnnnddddd" "01U1111001111001101110nnnnnddddd"
        except "00-01110-110000-----------------";
    /// FCVTZS and FCVTZU.
    Fcvtzs "0QU011101z100001101110nnnnnddddd" "0QU0111011111001101110nnnnnddddd"
        "01U111101z100001101110nnnnnddddd" "01U1111011111001101110nnnnnddddd"
        except "00-01110-110000-----------------";
    /// FCVTAS and FCVTAU.
    Fcvtas "0QU011100z100001110010nnnnnddddd" "0QU0111001111001110010nnnnnddddd"
        "01U111100z100001110010nnnnnddddd" "01U1111001111001110010nnnnnddddd"
        except "00-01110-110000-----------------";
    /// SCVTF and UCVTF.
    Cvtf "0QU011100z100001110110nnnnnddddd" "0QU0111001111001110110nnnnnddddd"
        "01U111100z100001110110nnnnnddddd" "01U1111001111001110110nnnnnddddd"
        except "00-01110-110000-----------------";
    /// URECPE and URSQRTE.
    RecipEstimateInt "0QU0111010100001110010nnnnnddddd";
    Frecpe "0Q0011101z100001110110nnnnnddddd" "0Q00111011111001110110nnnnnddddd"
        "010111101z100001110110nnnnnddddd" "0101111011111001110110nnnnnddddd"
        except "00-01110-110000-----------------";
    Frsqrte "0Q1011101z100001110110nnnnnddddd" "0Q10111011111001110110nnnnnddddd"
        "011111101z100001110110nnnnnddddd" "0111111011111001110110nnnnnddddd"
        except "00-01110-110000-----------------";
    Frecpx "010111101z100001111110nnnnnddddd" "0101111011111001111110nnnnnddddd";
    Fsqrt "0Q1011101z100001111110nnnnnddddd" "0Q10111011111001111110nnnnnddddd"
        except "00-01110-110000-----------------";
    FcmgtZero "0Q0011101z100000110010nnnnnddddd" "0Q00111011111000110010nnnnnddddd"
        "010111101z100000110010nnnnnddddd" "0101111011111000110010nnnnnddddd"
        except "00-01110-110000-----------------";
    FcmgeZero "0Q1011101z100000110010nnnnnddddd" "0Q10111011111000110010nnnnnddddd"
        "011111101z100000110010nnnnnddddd" "0111111011111000110010nnnnnddddd"
        except "00-01110-110000-----------------";
    FcmeqZero "0Q0011101z100000110110nnnnnddddd" "0Q00111011111000110110nnnnnddddd"
        "010111101z100000110110nnnnnddddd" "0101111011111000110110nnnnnddddd"
        except "00-01110-110000-----------------";
    FcmleZero "0Q1011101z100000110110nnnnnddddd" "0Q10111011111000110110nnnnnddddd"
        "011111101z100000110110nnnnnddddd" "0111111011111000110110nnnnnddddd"
        except "00-01110-110000-----------------";
    FcmltZero "0Q0011101z100000111010nnnnnddddd" "0Q00111011111000111010nnnnnddddd"
        "010111101z100000111010nnnnnddddd" "0101111011111000111010nnnnnddddd"
        except "00-01110-110000-----------------";
    Fabs "0Q0011101z100000111110nnnnnddddd" "0Q00111011111000111110nnnnnddddd"
        except "00-01110-110000-----------------";
    Fneg "0Q1011101z100000111110nnnnnddddd" "0Q10111011111000111110nnnnnddddd"
        except "00-01110-110000-----------------";

    // Vectors: across the lanes, and pairs into a scalar.
    /// SADDLV and UADDLV.
    AddLongAcross "0QU01110zz110000001110nnnnnddddd"
        except "--------11----------------------" "00------10----------------------";
    MaxAcross "0QU01110zz110000101010nnnnnddddd"
        except "--------11----------------------" "00------10----------------------";
    MinAcross "0QU01110zz110001101010nnnnnddddd"
        except "--------11----------------------" "00------10----------------------";
    AddAcross "0Q001110zz110001101110nnnnnddddd"
        except "--------11----------------------" "00------10----------------------";
    /// FMAXNMV and FMINNMV. Single precision has U set, and half has not.
    FmaxnmAcross "01101110o0110000110010nnnnnddddd" "0Q001110o0110000110010nnnnnddddd";
    /// FMAXV and FMINV.
    FmaxAcross "01101110o0110000111110nnnnnddddd" "0Q001110o0110000111110nnnnnddddd";
    AddpScalar "0101111011110001101110nnnnnddddd";
    /// FMAXNMP and FMINNMP.
    FmaxnmpScalar "01111110oz110000110010nnnnnddddd" "01011110o0110000110010nnnnnddddd";
    FaddpScalar "011111100z110000110110nnnnnddddd" "0101111000110000110110nnnnnddddd";
    /// FMAXP and FMINP.
    FmaxpScalar "01111110oz110000111110nnnnnddddd" "01011110o0110000111110nnnnnddddd";

    // Vectors: moves and permutations.
    DupElement "0Q001110000iiiii000001nnnnnddddd"
        except "------------0000----------------" "-0----------1000----------------";
    DupScalar "01011110000iiiii000001nnnnnddddd"
        except "------------0000----------------";
    DupGeneral "0Q001110000iiiii000011nnnnnddddd"
        except "------------0000----------------" "-0----------1000----------------";
    Smov "0Q001110000iiiii001011nnnnnddddd"
        except "------------0000----------------" "------------1000----------------"
          "-0-----------100----------------";
    Umov "0Q001110000iiiii001111nnnnnddddd"
        except "------------0000----------------" "-0----------1000----------------"
          "-1-------------1----------------" "-1------------10----------------"
          "-1-----------100----------------";
    InsGeneral "01001110000iiiii000111nnnnnddddd"
        except "------------0000----------------";
    InsElement "01101110000iiiii0jjjj1nnnnnddddd"
        except "------------0000----------------";
    Ext "0Q101110000mmmmm0iiii0nnnnnddddd"
        except "-0---------------1--------------";
    /// TBL and TBX.
    Table "0Q001110000mmmmm0LLo00nnnnnddddd";
    Uzp "0Q001110zz0mmmmm0o0110nnnnnddddd"
        except "00------11----------------------";
    Trn "0Q001110zz0mmmmm0o1010nnnnnddddd"
        except "00------11----------------------";
    Zip "0Q001110zz0mmmmm0o1110nnnnnddddd"
        except "00------11----------------------";
    /// MOVI, MVNI, ORR, BIC and FMOV.
    ModifiedImm "0Qo0111100000abcmmmm01defghddddd" "0Q00111100000abc111111defghddddd"
        except "001-------------111101----------";

    // Vectors: shifts by a number, and fixed point.
    /// SSHR and USHR.
    ShrImm "0QU011110IIIIiii000001nnnnnddddd" "01U1111101IIIiii000001nnnnnddddd"
        except "---------0000-------------------" "00-0-----1----------------------";
    /// SSRA and USRA.
    SraImm "0QU011110IIIIiii000101nnnnnddddd" "01U1111101IIIiii000101nnnnnddddd"
        except "---------0000-------------------" "00-0-----1----------------------";
    RshrImm "0QU011110IIIIiii001001nnnnnddddd" "01U1111101IIIiii001001nnnnnddddd"
        except "---------0000-------------------" "00-0-----1----------------------";
    RsraImm "0QU011110IIIIiii001101nnnnnddddd" "01U1111101IIIiii001101nnnnnddddd"
        except "---------0000-------------------" "00-0-----1----------------------";
    Sri "0Q1011110IIIIiii010001nnnnnddddd" "0111111101IIIiii010001nnnnnddddd"
        except "---------0000-------------------" "00-0-----1----------------------";
    /// SHL and SLI.
    ShlSli "0QU011110IIIIiii010101nnnnnddddd" "01U1111101IIIiii010101nnnnnddddd"
        except "---------0000-------------------" "00-0-----1----------------------";
    Qshlu "0Q1011110IIIIiii011001nnnnnddddd" "011111110IIIIiii011001nnnnnddddd"
        except "---------0000-------------------" "00-0-----1----------------------";
    QshlImm "0QU011110IIIIiii011101nnnnnddddd" "01U111110IIIIiii011101nnnnnddddd"
        except "---------0000-------------------" "00-0-----1----------------------";
    /// SHRN and RSHRN.
    Shrn "0Q0011110IIIIiii1000r1nnnnnddddd"
        except "---------0000-------------------" "---------1----------------------";
    /// SQSHRUN and SQRSHRUN.
    Qshrun "0Q1011110IIIIiii1000r1nnnnnddddd" "011111110IIIIiii1000r1nnnnnddddd"
        except "---------0000-------------------" "---------1----------------------";
    /// SQSHRN, UQSHRN, SQRSHRN and UQRSHRN.
    Qshrn "0QU011110IIIIiii1001r1nnnnnddddd" "01U111110IIIIiii1001r1nnnnnddddd"
        except "---------0000-------------------" "---------1----------------------";
    /// SSHLL and USHLL.
    Shll2 "0QU011110IIIIiii101001nnnnnddddd"
        except "---------0000-------------------" "---------1----------------------";
    /// SCVTF and UCVTF of fixed point.
    CvtfFixedVector "0QU011110IIIIiii111001nnnnnddddd" "01U111110IIIIiii111001nnnnnddddd"
        except "---------000--------------------" "00-0-----1----------------------";
    /// FCVTZS and FCVTZU to fixed point.
    FcvtFixedVector "0QU011110IIIIiii111111nnnnnddddd" "01U111110IIIIiii111111nnnnnddddd"
        except "---------000--------------------" "00-0-----1----------------------";

    // Vectors: by one element of the second register.
    /// MLA and MLS.
    MlaMlsElement "0Q101111zzLMmmmm0s00H0nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    MulElement "0Q001111zzLMmmmm1000H0nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    /// SMLAL, UMLAL, SMLSL and UMLSL.
    MlalMlslElement "0QU01111zzLMmmmm0s10H0nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    MullElement "0QU01111zzLMmmmm1010H0nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    /// SQDMLAL and SQDMLSL.
    QdmlalElement "0Q001111zzLMmmmm0s11H0nnnnnddddd" "01011111zzLMmmmm0s11H0nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    QdmullElement "0Q001111zzLMmmmm1011H0nnnnnddddd" "01011111zzLMmmmm1011H0nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    /// SQDMULH and SQRDMULH.
    QdmulhElement "0Q001111zzLMmmmm110rH0nnnnnddddd" "01011111zzLMmmmm110rH0nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    /// SQRDMLAH and SQRDMLSH.
    QrdmlahElement "0Q101111zzLMmmmm11s1H0nnnnnddddd" "01111111zzLMmmmm11s1H0nnnnnddddd"
        except "--------11----------------------" "--------00----------------------";
    DotElement "0QU0111110LMmmmm1110H0nnnnnddddd";
    /// FMLA and FMLS.
    FmlaFmlsElement "0Q001111zzLMmmmm0s01H0nnnnnddddd" "01011111zzLMmmmm0s01H0nnnnnddddd"
        except "--------01----------------------" "--------111---------------------"
          "00-0----11----------------------";
    FmulElement "0Q001111zzLMmmmm1001H0nnnnnddddd" "01011111zzLMmmmm1001H0nnnnnddddd"
        except "--------01----------------------" "--------111---------------------"
          "00-0----11----------------------";
    FmulxElement "0Q101111zzLMmmmm1001H0nnnnnddddd" "01111111zzLMmmmm1001H0nnnnnddddd"
        except "--------01----------------------" "--------111---------------------"
          "00-0----11----------------------";

    // Cryptography.
    /// AESE, AESD, AESMC and AESIMC.
    Aes "0100111000101000010o10nnnnnddddd" "0100111000101000011o10nnnnnddddd";
    /// SHA1C, SHA1P and SHA1M.
    Sha1Three "01011110000mmmmm000o00nnnnnddddd" "01011110000mmmmm001000nnnnnddddd";
    Sha1su0 "01011110000mmmmm001100nnnnnddddd";
    /// SHA256H and SHA256H2.
    Sha256h "01011110000mmmmm010o00nnnnnddddd";
    Sha256su1 "01011110000mmmmm011000nnnnnddddd";
    Sha1h "0101111000101000000010nnnnnddddd";
    Sha1su1 "0101111000101000000110nnnnnddddd";
    Sha256su0 "0101111000101000001010nnnnnddddd";
}

/// Bits 28 to 21 and 15 to 10, which tell most operations apart.
const fn bucket(word: u32) -> usize {
    ((word >> 21 & 0xff) << 6 | word >> 10 & 0x3f) as usize
}

/// For each bucket, the rows that a word in it can match: a range of the second list.
type Index = (Vec<(u16, u16)>, Vec<u16>);

static INDEX: LazyLock<Index> = LazyLock::new(|| {
    let (fixed, mut ranges, mut rows) = (0x1fe0_fc00, Vec::new(), Vec::new());
    for n in 0..1 << 14 {
        let word = n >> 6 << 21 | (n & 0x3f) << 10;
        let first = rows.len();
        rows.extend((0u16..).zip(ROWS).filter_map(|(i, row)| {
            row.patterns.iter().any(|p| (word ^ p.value) & p.mask & fixed == 0).then_some(i)
        }));
        ranges.push((first as u16, rows.len() as u16));
    }
    assert!(rows.len() < usize::from(u16::MAX), "the index fits its numbers");
    (ranges, rows)
});

fn candidates(word: u32) -> impl Iterator<Item = &'static Row> {
    let (ranges, rows) = &*INDEX;
    let (first, end) = ranges[bucket(word)];
    rows[usize::from(first)..usize::from(end)].iter().map(|&row| &ROWS[usize::from(row)])
}

/// What `word` does, or `None` when the processor has no such instruction.
#[must_use]
pub fn decode(word: u32) -> Option<Op> {
    candidates(word).find(|row| row.matches(word)).map(|row| row.op)
}

/// [`decode`] with a memory of the last words. What a word does never changes, so nothing in it gets old.
pub struct Decoder(Box<[(u32, Option<Op>); Self::ENTRIES]>);

impl Decoder {
    const ENTRIES: usize = 1 << 14;

    /// One that remembers nothing yet.
    #[must_use]
    pub fn new() -> Self {
        let entries = vec![(0, decode(0)); Self::ENTRIES].into_boxed_slice();
        Self(entries.try_into().expect("it has this size"))
    }

    /// The same as [`decode`].
    #[inline(always)]
    pub fn decode(&mut self, word: u32) -> Option<Op> {
        let entry = &mut self.0[(word.wrapping_mul(0x9e37_79b1) >> 18) as usize];
        if entry.0 != word {
            *entry = (word, decode(word));
        }
        entry.1
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Each pattern of the table: its operation, the bits that are fixed, and their values. For tools that make instructions.
/// [`decode`] still has the last word, as it knows what is unallocated.
pub fn patterns() -> impl Iterator<Item = (Op, u32, u32)> {
    ROWS.iter().flat_map(|row| row.patterns.iter().map(|p| (row.op, p.mask, p.value)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The number of allocated words is the one that `decoder-against-llvm` was run with.
    /// All 2^32 words against every row that could match, on some threads. A row that is not in a word's bucket differs
    /// from the word in a fixed bit.
    #[test]
    fn every_word_matches_one_row_or_none() {
        const THREADS: u32 = 5;
        let counts: Vec<u64> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..THREADS)
                .map(|n| {
                    scope.spawn(move || {
                        let mut allocated = 0;
                        for high in (0..1 << 16).filter(|high| high % THREADS == n) {
                            for low in 0..1 << 16 {
                                let word = high << 16 | low;
                                let found =
                                    candidates(word).filter(|row| row.matches(word)).count();
                                assert!(found <= 1, "{word:#010x} matches {found} rows");
                                allocated += found as u64;
                            }
                        }
                        allocated
                    })
                })
                .collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        assert_eq!(counts.iter().sum::<u64>(), 1_309_884_422);
    }
}
