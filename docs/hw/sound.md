# Sound

A game does not mix its sound itself. Two hundred times in a second it tells the console's sound renderer
which voices play, through which mixes and effects they go, and which device plays the result. The renderer
answers how far each voice is. `crates/nx2-audio` does what the console's sound processor does with that. It
has no thread, no clock and no output of its own: it takes an update, reads the voices' data in the game's memory, and returns
the samples of a frame of 5 ms for each device. The requests around it (`audren:u`, `audout:u`, `auddmg`,
and hardware Opus decoding via `hwopus` and Switch 2 async `hwacod`) live in `crates/nx2-services`
([The services](services.md)).

The rules and formulas are ported from Lichii's `audio_core/renderer`. How they were checked is below.

## A frame

Everything is mixed in buffers of 240 samples at 48,000 Hz (160 when a game asks for 32,000 Hz), one buffer
for each channel of each mix. Samples are integers with the range of 16 bits, and may be louder until the end.

1. **Voices.** Each channel of a voice reads its data, is resampled, goes through up to two filters, gets the
   voice's volume, and is added to the buffers of a mix, with a volume for each. With a *splitter* it goes to
   several mixes.
2. **Mixes**, those that are farthest from the final one first. The effects of a mix run in the order that the game gives. Then it is
   added to the next mix, or to several with a splitter.
3. **The final mix** gets its volume.
4. **Sinks** take buffers of the final mix as channels: a device, or a ring in the game's memory. A device can fold
   six channels into two. Samples outside 16 bits are cut.

A volume that changes goes in a straight line from the old to the new one within a frame. When a voice ends or
stops, its last sample fades away in the buffer it went to, so that nothing clicks.

## Voices

| | |
|---|---|
| Formats | 16-bit integers, 32-bit floats, ADPCM (14 samples in 8 bytes). Others are silent |
| Data | Up to four pieces in a row, each with a start, an end, a range to repeat and how often |
| Resampling | Four, eight or one sample for each that comes out. The tables depend on the ratio |
| Channels | Up to six, interleaved in one piece of data |

## Effects

Mixer, delay, reverb, the I3DL2 reverb, filter, limiter, compressor, and two that exchange samples with the
game through rings in its memory: Aux gets samples and gives others back, Capture only gets them.

## How it was checked

`crates/nx2-audio/tests/reference/` has a program that runs Lichii's own source files, unchanged, on made-up data. Its
output is in `expected.txt`: 87 cases, each with a hash of every sample. `nx2-audio` gives the same samples for all
of them. `reference.sh` makes the file again from a checkout of Lichii.

The cases have all three formats, the three kinds of resampling with several ratios, repeats, volumes, fading, filters,
delay, both reverbs, the limiter and the compressor (each with one, two, four and six channels), the resampling of 40, 80 and 160 samples to 240, and folding.

**Not compared with Lichii by running it:** the order of voices, mixes and sinks, splitters, Aux and Capture, and
how an update is read. They follow its source, and have tests of their own. **Nothing was compared with a console.**

## Kept as in the base, and suspicious

- Rounding to whole numbers goes up from two thirds and not from a half in the formulas that use `Fixed::round`.
- The reverb takes its new numbers only a quarter of the way with each update, also at its start.
- The compressor's logarithm loses whole powers of two.
- Filters in a splitter's targets are read and not applied.

## Different from the base

- **Capture** writes its counters into its header. Lichii's address for them is 0x40 too high, which puts them among the samples.
- **Data that repeats without a range** repeats as a whole, which is a guess. Lichii plays it once, and then silence.
- A pitch of 0 is silent, numbers outside a table are refused or ignored, and memory that is not mapped is silence.

## Hardware Opus (`hwopus` and `hwacod`)

Hardware Opus decoding is handled in `crates/nx2-services/src/opus.rs` using the `opus` crate over
`opusic-sys` (libopus), supporting single-stream and multi-stream Opus packets at 8, 12, 16, 24,
and 48 kHz as well as Switch 2's async hardware audio codec interface (`hwacod`), following Lichii's
`hardware_opus_decoder_manager.cpp` and `hardware_audio_codec.cpp`.

## Missing

- Voices are never dropped when time is short, and no DSP performance times are measured for the game.
- Voice data pointers are not checked against the memory pools that a game attached.
