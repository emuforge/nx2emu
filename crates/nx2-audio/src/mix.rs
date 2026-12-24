//! Mixes, splitters, and the order in which mixes are done.

use crate::raw::{float, floats, number, word};
use crate::voice::{MOST_BUFFERS, Target};

/// One target of a splitter, with the volume of each buffer that it goes to.
#[derive(Clone, Default, Debug)]
pub(crate) struct Destination {
    used: bool,
    mix: i32,
    pub volumes: [f32; MOST_BUFFERS],
    pub before: [f32; MOST_BUFFERS],
    /// It was mixed in this frame.
    pub mixed: bool,
}

impl Destination {
    /// The mix that it goes to.
    pub fn mix(&self) -> Option<usize> {
        if self.used { usize::try_from(self.mix).ok() } else { None }
    }
}

/// Sends one sound to more than one mix. The targets take the channels in turn.
#[derive(Clone, Default, Debug)]
pub(crate) struct Splitter {
    pub destinations: Vec<usize>,
    changed: bool,
}

#[derive(Default, Debug)]
pub(crate) struct Splitters {
    pub all: Vec<Splitter>,
    pub destinations: Vec<Destination>,
}

impl Splitters {
    pub fn new(count: usize, destinations: usize) -> Self {
        let changed = Splitter { changed: true, ..Splitter::default() };
        Self { all: vec![changed; count], destinations: vec![Destination::default(); destinations] }
    }

    fn used(&self) -> bool {
        !self.all.is_empty() && !self.destinations.is_empty()
    }

    /// The targets of a splitter, by their place in it.
    pub fn of(&self, splitter: usize) -> &[usize] {
        self.all.get(splitter).map_or(&[], |splitter| &splitter.destinations)
    }

    pub fn update(&mut self, raw: &[u8], revision: u32) -> Option<()> {
        const HEADER: u32 = u32::from_le_bytes(*b"SNDH");
        const SPLITTER: u32 = u32::from_le_bytes(*b"SNDI");
        const DESTINATION: u32 = u32::from_le_bytes(*b"SNDD");
        if !self.used() {
            return Some(());
        }
        if word(raw, 0) != HEADER {
            return None;
        }
        let [splitters, destinations] = [4, 8].map(|at| word(raw, at) as usize);
        self.all.iter_mut().for_each(|splitter| splitter.changed = false);
        let mut rest = raw.get(0x20..)?;
        for _ in 0..splitters {
            if word(rest, 0) != SPLITTER {
                continue;
            }
            let splitter = self.all.get_mut(word(rest, 4) as usize)?;
            let said = word(rest, 0xc) as usize;
            let ids = rest.get(0x10..)?.get(..said.checked_mul(4)?)?.as_chunks::<4>().0;
            splitter.destinations = ids.iter().map(|id| u32::from_le_bytes(*id) as usize).collect();
            if splitter.destinations.iter().any(|id| *id >= self.destinations.len()) {
                return None;
            }
            splitter.changed = true;
            rest = rest.get(0x1c + said * 4..)?;
        }
        // From version 12 on, filters lie before the last fields. The base does not apply them either.
        let (size, used) = match revision {
            0..12 => (0x70, 0x6c),
            12..15 => (0x90, 0x84),
            _ => (0xa8, 0x9c),
        };
        for _ in 0..destinations {
            if word(rest, 0) != DESTINATION {
                continue;
            }
            let destination = self.destinations.get_mut(word(rest, 4) as usize)?;
            let was_used = destination.used;
            destination.volumes = floats(rest, 8);
            destination.mix = number(rest, 0x68);
            destination.used = *rest.get(used)? != 0;
            if !was_used && destination.used {
                destination.before = destination.volumes;
                destination.mixed = false;
            }
            rest = rest.get(size..)?;
        }
        Some(())
    }

    /// After the voices of a frame, whose volumes have now arrived.
    pub fn settle(&mut self) {
        for id in self.all.iter().flat_map(|splitter| &splitter.destinations) {
            let destination = &mut self.destinations[*id];
            if std::mem::take(&mut destination.mixed) && destination.used {
                destination.before = destination.volumes;
            }
        }
    }
}

#[derive(Clone, Default, Debug)]
pub(crate) struct Mix {
    pub used: bool,
    pub volume: f32,
    /// Its buffers: the first one, and how many.
    pub first: usize,
    pub count: usize,
    pub volumes: Vec<[f32; MOST_BUFFERS]>,
    pub target: Target,
    /// Its effects, in their order.
    pub effects: Vec<usize>,
}

#[derive(Debug)]
pub(crate) struct Mixes {
    pub all: Vec<Mix>,
    /// Those that go into others come before them.
    pub order: Vec<usize>,
    /// Which mix goes into which.
    edges: Vec<bool>,
}

impl Mixes {
    pub fn new(count: usize) -> Self {
        Self {
            all: vec![Mix::default(); count],
            order: (0..count).collect(),
            edges: vec![false; count * count],
        }
    }

    /// `effects` has the mix and the place in it for each effect.
    pub fn update(
        &mut self,
        raw: &[u8],
        revision: u32,
        buffers: usize,
        effects: &[Option<(usize, usize)>],
        splitters: &Splitters,
    ) -> Option<()> {
        const SIZE: usize = 0x930;
        let changes_only = revision >= 7;
        let (said, raw) = if changes_only {
            (word(raw, 4) as usize, raw.get(0x20..)?)
        } else {
            (self.all.len(), raw)
        };
        if raw.len() != said.checked_mul(SIZE)? {
            return None;
        }
        let used = raw.as_chunks::<SIZE>().0.iter().filter(|raw| raw[0xc] != 0);
        if used.map(|raw| word(raw, 8) as usize).try_fold(0_usize, usize::checked_add)? > buffers {
            return None;
        }
        let mut sort = false;
        for (n, raw) in raw.as_chunks::<SIZE>().0.iter().enumerate() {
            let id = if changes_only { word(raw, 0x10) as usize } else { n };
            let mix = self.all.get_mut(id)?;
            let used = raw[0xc] != 0;
            sort |= mix.used != used;
            mix.used = used;
            mix.effects.clear();
            if !used {
                continue;
            }
            mix.volume = float(raw, 0);
            mix.count = (word(raw, 8) as usize).min(MOST_BUFFERS);
            let rows = 0..mix.count;
            mix.volumes = rows.map(|row| floats(raw, 0x24 + row * MOST_BUFFERS * 4)).collect();
            let mut places = vec![None; effects.len()];
            for (n, effect) in effects.iter().enumerate() {
                if let Some((of, place)) = effect
                    && *of == id
                {
                    let Some(slot) = places.get_mut(*place) else { break };
                    *slot = Some(n);
                }
            }
            mix.effects = places.into_iter().map_while(|effect| effect).collect();
            let splitter = if revision >= 2 { number(raw, 0x928) } else { -1 };
            sort |= self.connect(id, Target::read(number(raw, 0x924), splitter), splitters);
        }
        if sort { self.sort(splitters) } else { Some(()) }
    }

    fn connect(&mut self, id: usize, target: Target, splitters: &Splitters) -> bool {
        let count = self.all.len();
        let new_splitter = matches!(self.all[id].target, Target::Splitter(at)
            if splitters.all.get(at).is_some_and(|splitter| splitter.changed));
        if self.all[id].target == target && !new_splitter {
            return false;
        }
        self.all[id].target = target;
        let edges = &mut self.edges[id * count..][..count];
        edges.fill(false);
        let mut connect = |to: usize| {
            if let Some(edge) = edges.get_mut(to) {
                *edge = true;
            }
        };
        match target {
            Target::Nowhere => {}
            Target::Mix(to) => connect(to),
            Target::Splitter(at) => {
                let ids = splitters.of(at).iter();
                ids.filter_map(|id| splitters.destinations[*id].mix()).for_each(connect);
            }
        }
        true
    }

    fn sort(&mut self, splitters: &Splitters) -> Option<()> {
        if splitters.used() {
            self.order = self.by_edges()?;
        } else {
            let distances: Vec<_> = (0..self.all.len()).map(|id| self.distance(id)).collect();
            self.order = (0..self.all.len()).collect();
            // The farthest first. What does not reach the final mix is last.
            self.order.sort_by_key(|id| std::cmp::Reverse(distances[*id]));
        }
        let mut first = 0;
        for id in &self.order {
            let mix = &mut self.all[*id];
            if mix.used {
                mix.first = first;
                first += mix.count;
            }
        }
        Some(())
    }

    /// How many mixes there are from this one to the final one.
    fn distance(&self, mut id: usize) -> Option<usize> {
        if !self.all[id].used {
            return None;
        }
        for distance in 0..self.all.len() {
            if id == 0 {
                return Some(distance);
            }
            let Target::Mix(to) = self.all.get(id)?.target else { return None };
            id = to;
        }
        None
    }

    /// A walk through the graph, deep first. `None` when mixes go in a circle.
    fn by_edges(&self) -> Option<Vec<usize>> {
        #[derive(Clone, Copy, PartialEq)]
        enum Seen {
            No,
            Open,
            Done,
        }
        let count = self.all.len();
        let mut seen = vec![Seen::No; count];
        let mut done = Vec::with_capacity(count);
        for from in 0..count {
            let mut stack = vec![from];
            while let Some(&id) = stack.last() {
                match seen[id] {
                    Seen::No => seen[id] = Seen::Open,
                    Seen::Open => {
                        seen[id] = Seen::Done;
                        done.push(id);
                        stack.pop();
                        continue;
                    }
                    Seen::Done => {
                        stack.pop();
                        continue;
                    }
                }
                for to in (0..count).filter(|to| self.edges[id * count + to]) {
                    match seen[to] {
                        Seen::No => stack.push(to),
                        Seen::Open => return None,
                        Seen::Done => {}
                    }
                }
            }
        }
        done.reverse();
        Some(done)
    }
}
