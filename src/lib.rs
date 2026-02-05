// MIT

//! # QuickFit allocator for small objects.
//!
//! This is an implementation of the QuickFit[Wei88] allocator
//! for small objects, suitable for managing small heaps in
//! memory constrained environments, such as boot loaders and
//! standalone debuggers.
//!
//! [Wei88] Charles B. Weinstock and William A. Wulf. 1988.
//! Quick Fit: An Efficient Algorithm for Heap Storage
//! Allocation.  ACM SIGPLAN Notices 23, 10 (Oct. 1988),
//! 141-148.  https://doi.org/10.1145/51607.51619

extern crate alloc;

use alloc::alloc::Layout;
use core::ptr::NonNull;
use core::{mem, ptr, slice};

const ALLOC_UNIT_SHIFT: usize = 6;
const ALLOC_UNIT_SIZE: usize = 1 << ALLOC_UNIT_SHIFT;
const MIN_ALLOC_SIZE: usize = ALLOC_UNIT_SIZE;

const NUM_QLISTS: usize = 14 - ALLOC_UNIT_SHIFT + 1;
const NIL: *mut u8 = ptr::null_mut();

/// A linked block header, containing size, alignment, and
/// address information for the block.  This is used for both
/// linking unallocated blocks into one of the free lists, and
/// for keeping track of blocks allocated from the `misc` list.
///
/// For irregularly sized allocations, the header keeps track of
/// the block's layout data, its virtual address, and a link
/// pointer.  The header for irregularly sized allocations is
/// either not in any list (if freshly allocated and not yet
/// freed), or in one of two lists: the free list, or a hash
/// chain of allocated blocks.  The issue is that we need some
/// way to preserve the allocation size and alignment after the
/// initial allocation from the tail.  Because misc blocks can
/// be reallocated in a first-fit manner, this can change over
/// time.
///
/// For block on one of the quick lists, the size and address
/// fields are ignored and we only use the link pointer to point
/// to the next entry in the list.
#[derive(Debug)]
#[repr(C, align(64))]
struct Header {
    next: Option<NonNull<Header>>,
    addr: *mut u8,
    size: usize,
    align: usize,
}

impl Header {
    /// Return a new header for a block of the given size at the
    /// given address.
    pub fn new(addr: *mut u8, size: usize, align: usize, next: Option<NonNull<Header>>) -> Header {
        Header {
            next,
            addr,
            size,
            align,
        }
    }
}

const NUM_HASH_BUCKETS: usize = 31; // Prime.

pub struct QuickFit<'a> {
    qlists: [Option<NonNull<Header>>; NUM_QLISTS],
    misc: Option<NonNull<Header>>,
    allocated_misc: [Option<NonNull<Header>>; NUM_HASH_BUCKETS],
    tail: Option<&'a mut [u8]>,
}

impl<'a> QuickFit<'a> {
    /// Constructs a quick QuickFit from the given `tail`.
    pub fn new(tail: &'a mut [u8]) -> QuickFit<'a> {
        let qlists = [None; NUM_QLISTS];
        let misc = None;
        let allocated_misc = [None; NUM_HASH_BUCKETS];
        let tail = Some(tail);
        QuickFit {
            qlists,
            misc,
            allocated_misc,
            tail,
        }
    }

    pub fn malloc(&mut self, layout: Layout) -> *mut u8 {
        let (size, align) = Self::adjust(layout);
        let k: usize = size.ilog2() as usize - ALLOC_UNIT_SHIFT;
        let p = if k < NUM_QLISTS && align <= size {
            let (node, list) = Self::head(self.qlists[k].take());
            self.qlists[k] = list;
            node.map(|header| unsafe { header.as_ref() }.addr)
        } else {
            self.alloc_misc(layout)
        };
        p.or_else(|| self.alloc_tail(size, align)).unwrap_or(NIL)
    }

    fn adjust(layout: Layout) -> (usize, usize) {
        let size = usize::max(MIN_ALLOC_SIZE, layout.size().next_power_of_two());
        let align = usize::max(layout.align(), size);
        (size, align)
    }

    /// Allocates a block from the misc list.  A simple
    /// first-fit allocator.
    fn alloc_misc(&mut self, layout: Layout) -> Option<*mut u8> {
        let size = layout.size();
        let align = layout.align();
        let (node, list) = Self::unlink(self.misc.take(), |node| {
            size <= node.size && align <= node.align
        });
        self.misc = list;
        node.map(|mut header| {
            let header = unsafe { header.as_mut() };
            let k = Self::hash(header.addr);
            header.next = self.allocated_misc[k].take();
            self.allocated_misc[k] = NonNull::new(header);
            header.addr
        })
    }

    /// Allocates an aligned block of size `size` from `tail`.
    /// If `tail` is not already aligned to the given alignment,
    /// then we align `tail` appropriately, and we try to free
    /// blocks from the resulting hole into the quick lists.
    fn alloc_tail(&mut self, size: usize, align: usize) -> Option<*mut u8> {
        let tail = self.tail.take()?;
        match Self::try_alloc(tail, size, align) {
            Ok((prefix, alloc, suffix)) => {
                self.tail = Some(suffix);
                self.free_prefix(prefix);
                Some(alloc.as_mut_ptr())
            }
            Err(tail) => {
                self.tail = Some(tail);
                None
            }
        }
    }

    /// Attempts to allocate a block if the given size and with
    /// the given alignment from the given slice.  Returns the
    /// prefix, allocated region, and suffix of the block.
    fn try_alloc(
        block: &mut [u8],
        size: usize,
        align: usize,
    ) -> Result<(&mut [u8], &mut [u8], &mut [u8]), &mut [u8]> {
        let adelta = block.as_ptr().align_offset(align);
        if block.len() < adelta + size {
            return Err(block);
        }
        let (prefix, block) = block.split_at_mut(adelta);
        let (alloc, suffix) = block.split_at_mut(size);
        Ok((prefix, alloc, suffix))
    }

    /// Frees a prefix that came from a tail allocation.  This
    /// attempts to store blocks to the quick lists.
    fn free_prefix(&mut self, prefix: &'a mut [u8]) {
        let mut prefix = Self::align_prefix(prefix);
        while let Some(rest) = self.try_free_prefix(prefix) {
            prefix = rest;
        }
    }

    /// Aligns the prefix to the minimum allocation size.
    fn align_prefix(prefix: &mut [u8]) -> &mut [u8] {
        let ptr = prefix.as_mut_ptr();
        let len = prefix.len();
        let offset = ptr.align_offset(MIN_ALLOC_SIZE);
        assert!(offset <= len);
        unsafe { slice::from_raw_parts_mut(ptr.wrapping_add(offset), len - offset) }
    }

    /// Tries to free the largest section of the prefix that it
    /// can.
    fn try_free_prefix(&mut self, prefix: &'a mut [u8]) -> Option<&'a mut [u8]> {
        let ptr: *mut u8 = prefix.as_mut_ptr();
        for k in (0..NUM_QLISTS).rev() {
            let size = 1 << (k + ALLOC_UNIT_SHIFT);
            if prefix.len() >= size && ptr.align_offset(size) == 0 {
                let (_, rest) = prefix.split_at_mut(size);
                self.free(ptr, Layout::from_size_align(size, size).unwrap());
                return (rest.len() >= MIN_ALLOC_SIZE).then_some(rest);
            }
        }
        None
    }

    /// Frees a block of memory characterized by the `layout`
    /// argument.  If the block can be freed to one of the
    /// quick lists, it is; otherwise, it is treated as a misc
    /// block and freed there.
    pub fn free(&mut self, block: *mut u8, layout: Layout) {
        assert!(!block.is_null());
        let (size, align) = Self::adjust(layout);
        let k: usize = size.ilog2() as usize - ALLOC_UNIT_SHIFT;
        if k < NUM_QLISTS && align <= size {
            let header = Header::new(block, size, align, self.qlists[k].take());
            let p = block as *mut Header;
            assert_eq!(p.align_offset(mem::align_of::<Header>()), 0);
            unsafe {
                ptr::write(p, header);
            }
            self.qlists[k] = NonNull::new(p);
        } else {
            self.free_misc(block, layout);
        }
    }

    /// Frees a block to the misc list.  This looks up the
    /// given address in the hash of allocated misc blocks to
    /// find its block header.  If that is not found, we assume
    /// that the block was allocated from the tail and this is
    /// the first time it's been freed, so we allocate a block
    /// header for it and link that into the free list.
    fn free_misc(&mut self, block: *mut u8, layout: Layout) {
        let mut header = self
            .unlink_allocated_misc(block)
            .or_else(|| {
                let header = Header::new(block, layout.size(), layout.align(), None);
                let hblock = self.malloc(Layout::for_value(&header)).cast();
                unsafe {
                    ptr::write(hblock, header);
                }
                NonNull::new(hblock)
            })
            .expect("header");
        let header = unsafe { header.as_mut() };
        header.next = self.misc.take();
        self.misc = NonNull::new(header);
    }

    /// Unlinks the header for the given address from the hash
    /// table for allocated misc blocks and returns it, if such
    /// a header exists.
    fn unlink_allocated_misc(&mut self, block: *mut u8) -> Option<NonNull<Header>> {
        let k = Self::hash(block);
        let list = self.allocated_misc[k].take();
        let (node, list) = Self::unlink(list, |node| node.addr == block);
        self.allocated_misc[k] = list;
        node
    }

    fn unlink<F>(
        mut list: Option<NonNull<Header>>,
        predicate: F,
    ) -> (Option<NonNull<Header>>, Option<NonNull<Header>>)
    where
        F: Fn(&Header) -> bool,
    {
        let mut prev: Option<NonNull<Header>> = None;
        while let Some(mut node) = list {
            let node = unsafe { node.as_mut() };
            if predicate(node) {
                let next = node.next.take();
                if let Some(mut prev) = prev {
                    let prev = unsafe { prev.as_mut() };
                    prev.next = next;
                } else {
                    list = next;
                }
                return (NonNull::new(node), list);
            }
            prev = NonNull::new(node);
            list = node.next;
        }
        (None, list)
    }

    fn head(list: Option<NonNull<Header>>) -> (Option<NonNull<Header>>, Option<NonNull<Header>>) {
        Self::unlink(list, |_| true)
    }

    // Bit mixing from Murmur3.
    fn hash(ptr: *mut u8) -> usize {
        let mut k = ptr.addr();
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51afd7ed558ccd);
        k ^= k >> 33;
        k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
        (k >> 33) % NUM_HASH_BUCKETS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::fmt;

    impl fmt::Debug for QuickFit<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fn fmt_list(f: &mut fmt::Formatter<'_>, indent: &str, mut list: Option<NonNull<Header>>, v: bool) -> fmt::Result {
                if list.is_none() {
                    f.write_str(indent)?;
                    return f.write_str("nil\n");

                }
                let mut k = 0;
                let mut prefix = String::from(indent);
                let mut sep = "[";
                while let Some(node) = list {
                    let node = unsafe { node.as_ref() };
                    if k == 4 {
                        k = 0;
                        f.write_str(",\n")?;
                        f.write_str("        ")?;
                        prefix = String::from("");
                    }
                    f.write_fmt(format_args!("{prefix}{sep}{addr:?}", addr = node.addr))?;
                    if v {
                        f.write_fmt(format_args!("({size}, {align})", size = node.size, align = node.align))?;
                    }
                    list = node.next;
                    prefix = String::from(",");
                    sep = " ";
                    k += 1;
                }
                f.write_str("],\n")
            }

            let Self {
                qlists,
                misc,
                allocated_misc,
                tail,
            } = self;
            f.write_str("QuickFit {\n")?;
            f.write_str("    qlists: [\n")?;
            for &list in qlists.iter() {
                fmt_list(f, "        ", list, false)?;
            }
            f.write_str("    ],\n")?;
            f.write_str("    misc: ")?;
            fmt_list(f, "", *misc, true)?;
            if allocated_misc.iter().all(|n| n.is_none()) {
                f.write_str("    allocated_misc: []\n")?;
            } else {
                f.write_str("    allocated_misc: [\n")?;
                for (k, list) in allocated_misc.iter().enumerate() {
                    if list.is_none() {
                        continue;
                    }
                    f.write_fmt(format_args!("      [{k}] = "))?;
                    fmt_list(f, "", *list, true)?;
                }
                f.write_str("    ],\n")?;
            }
            let tail = tail
                .as_ref()
                .map(|tail| format!("<{:#x?}, {}>", tail.as_ptr(), tail.len()))
                .unwrap_or(String::from("nil"));
            f.write_str("    tail: ")?;
            f.write_str(&tail)?;
            f.write_str("\n")?;
            f.write_str("}")
        }
    }

    #[test]
    fn create() {
        let mut tail = vec![0u8; 4 * 1024 * 1024];
        let mut a = QuickFit::new(&mut tail);

        let layout1 = Layout::from_size_align(118, 16).expect("layout");
        let bs1 = a.malloc(layout1);
        assert!(!bs1.is_null());
        println!("{a:#x?}");

        let layout4096 = Layout::from_size_align(4096, 4096).expect("4096 layout");
        let bs4096 = a.malloc(layout4096);
        assert!(!bs4096.is_null());
        println!("{a:#x?}");
        a.free(bs4096, layout4096);

        let layout2 = Layout::from_size_align(257, 16).expect("other layout");
        let bs2 = a.malloc(layout2);
        assert!(!bs2.is_null());
        println!("{a:#x?}");

        let layout512k = Layout::from_size_align(512 * 1024, 16).expect("512K");
        let bs512k = a.malloc(layout512k);
        assert!(!bs512k.is_null());

        a.free(bs512k, layout512k);
        a.free(bs1, layout1);
        a.free(bs2, layout2);

        let bs512k = a.malloc(layout512k);
        assert!(!bs512k.is_null());
        let layout4 = Layout::from_size_align(192, 16).expect("layout");
        let bs4 = a.malloc(layout4);
        assert!(!bs4.is_null());
        let bs3 = a.malloc(layout1);
        assert!(!bs3.is_null());
        println!("{a:#x?}");

        let layout5 = Layout::from_size_align(16, 4).expect("layout");
        let bs5 = a.malloc(layout5);
        assert!(!bs5.is_null());
        let bs6 = a.malloc(layout5);
        assert!(!bs6.is_null());

        let layout128k = Layout::from_size_align(127 * 1024, 16).expect("layout");
        let bs128_1 = a.malloc(layout128k);
        let bs128_2 = a.malloc(layout128k);
        let bs128_3: *mut u8 = a.malloc(layout128k);
        a.free(bs128_1, layout128k);
        a.free(bs128_3, layout128k);
        a.free(bs512k, layout512k);
        a.free(bs128_2, layout128k);

        let bs128_1 = a.malloc(layout128k);
        let bs128_2 = a.malloc(layout128k);
        let bs128_3: *mut u8 = a.malloc(layout128k);
        a.free(bs128_1, layout128k);
        println!("{a:#x?}");
        a.free(bs128_3, layout128k);
        a.free(bs128_2, layout128k);

        a.free(bs3, layout1);
        a.free(bs4, layout4);
        a.free(bs5, layout5);
        a.free(bs6, layout5);
        println!("{a:#x?}");
    }
}
