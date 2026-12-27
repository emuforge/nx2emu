//! Reusable object pool container (ported from upstream `object_pool.h`).

/// Arena-backed pool for reusing allocations across shader compilations.
#[derive(Debug, Clone)]
pub struct ObjectPool<T> {
    items: Vec<T>,
    initial_capacity: usize,
}

impl<T> Default for ObjectPool<T> {
    fn default() -> Self {
        Self::new(8192)
    }
}

impl<T> ObjectPool<T> {
    /// Creates an empty pool with an initial chunk capacity hint.
    #[must_use]
    pub fn new(chunk_size: usize) -> Self {
        Self { items: Vec::with_capacity(chunk_size), initial_capacity: chunk_size }
    }

    /// Inserts a new element and returns its zero-based index.
    pub fn create(&mut self, value: T) -> u32 {
        let idx = self.items.len() as u32;
        self.items.push(value);
        idx
    }

    /// Returns an immutable reference to the element at `index`.
    #[must_use]
    pub fn get(&self, index: u32) -> &T {
        &self.items[index as usize]
    }

    /// Returns a mutable reference to the element at `index`.
    #[must_use]
    pub fn get_mut(&mut self, index: u32) -> &mut T {
        &mut self.items[index as usize]
    }

    /// Returns the number of allocated objects.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if no objects are currently stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns a slice of all stored items.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.items
    }

    /// Returns a mutable slice of all stored items.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.items
    }

    /// Destroys all objects and keeps the allocated backing buffer for reuse.
    pub fn release_contents(&mut self) {
        self.items.clear();
    }

    /// Destroys all objects and shrinks the backing buffer back to the initial capacity.
    pub fn free(&mut self) {
        self.items.clear();
        self.items.shrink_to(self.initial_capacity);
    }
}
