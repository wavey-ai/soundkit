// Vorbis decoder written in Rust
//
// Copyright (c) 2016 est31 <MTest31@outlook.com>
// and contributors. All rights reserved.
// Licensed under MIT license, or Apache 2 license,
// at your option. Please see the LICENSE file
// attached to this source distribution for details.
// Modified by SoundKit in 2026 for the in-tree decoder core.

/*!
Huffman tree unpacking and traversal

This mod contains the `VorbisHuffmanTree` struct which
can be loaded from the `codebook_codeword_lengths` array
specified for each codebook in the vorbis setup header.

Once decoding is happening, you are more interested in
the `VorbisHuffmanIter` struct which provides you with
facilities to load a value bit by bit.
*/

const NONE_NODE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct HuffNode {
    // True iff every sub-tree in this tree
    // either has two direct children or none
    even_childs: bool,
    payload: Option<u32>,
    l: u32,
    r: u32,
}

impl HuffNode {
    #[inline(always)]
    fn empty() -> Self {
        Self {
            even_childs: true,
            payload: None,
            l: NONE_NODE,
            r: NONE_NODE,
        }
    }
}

fn insert_arena(nodes: &mut Vec<HuffNode>, idx: usize, payload: u32, depth: u8) -> bool {
    if nodes[idx].payload.is_some() {
        return false;
    }
    if depth == 0 {
        if nodes[idx].l != NONE_NODE || nodes[idx].r != NONE_NODE {
            return false;
        }
        nodes[idx].payload = Some(payload);
        return true;
    }
    if nodes[idx].even_childs {
        if nodes[idx].l != NONE_NODE {
            return false;
        }
        let new_idx = nodes.len();
        nodes.push(HuffNode::empty());
        insert_arena(nodes, new_idx, payload, depth - 1);
        nodes[idx].l = new_idx as u32;
        nodes[idx].even_childs = false;
        true
    } else {
        let left_idx = nodes[idx].l as usize;
        if !nodes[left_idx].even_childs && insert_arena(nodes, left_idx, payload, depth - 1) {
            let right_even = if nodes[idx].r != NONE_NODE {
                nodes[nodes[idx].r as usize].even_childs
            } else {
                false
            };
            nodes[idx].even_childs = nodes[left_idx].even_childs && right_even;
            return true;
        }
        let right_idx = if nodes[idx].r != NONE_NODE {
            nodes[idx].r as usize
        } else {
            let new_idx = nodes.len();
            nodes.push(HuffNode::empty());
            nodes[idx].r = new_idx as u32;
            new_idx
        };
        let success = insert_arena(nodes, right_idx, payload, depth - 1);
        nodes[idx].even_childs = nodes[left_idx].even_childs && nodes[right_idx].even_childs;
        success
    }
}

#[derive(Debug)]
pub enum HuffmanError {
    Overspecified,
    Underpopulated,
    InvalidSingleEntry,
}

const HINT_FLAG: u32 = 1u32 << 31;
const PAYLOAD_MASK: u32 = 0x00ff_ffff;

pub enum PeekedDataLookupResult<'l> {
    /// The supplied info is not enough to result in a payload directly.
    ///
    /// First param is the number of bits to advance.
    ///
    /// The returned iterator has state up to the count of bits that could be used.
    Iter(u8, VorbisHuffmanIter<'l>),
    /// The supplied info is enough to map to a payload
    ///
    /// First param is the number of bits to advance. Second is payload.
    PayloadFound(u8, u32),
}

/// Huffman tree representation
#[derive(Clone)]
pub struct VorbisHuffmanTree {
    // Format: three entries per non-leaf node, one entry per leaf node.
    // If the node is a leaf, the highest bit is 0 and the lower 31 bits are the payload.
    // If it has children, the highest bit is 1 and the next two entries are left/right indices.
    desc_prog: Vec<u32>,

    // Compact 8-bit direct lookup table (1 KiB total, 3x smaller than a tagged enum):
    // - `0`: inconclusive (no hint)
    // - bit 31 == 0, non-zero: leaf `(bits << 24) | payload` (`bits` in 1..=8, `payload < 2^24`)
    // - bit 31 == 1: inconclusive after 8 bits, `desc_prog` hint index in lower 31 bits.
    unrolled_entries: [u32; 256],
}

impl VorbisHuffmanTree {
    /// Constructs a new `VorbisHuffmanTree` instance from the passed array,
    /// like the vorbis spec demands.
    ///
    /// Returns the resulting tree if the array results in a valid (neither
    /// underspecified nor overspecified) tree.
    pub fn load_from_array(
        codebook_codeword_lengths: &[u8],
    ) -> Result<VorbisHuffmanTree, HuffmanError> {
        // First step: generate a flat arena tree representing the Huffman tree
        // without per-node heap allocations.
        let non_zero = codebook_codeword_lengths
            .iter()
            .filter(|&&len| len != 0)
            .count();
        let mut nodes = Vec::with_capacity(non_zero.saturating_mul(2).max(1));
        nodes.push(HuffNode::empty());
        let mut cnt: usize = 0;
        let mut last_valid_idx = None;
        for (i, &codeword_length) in codebook_codeword_lengths.iter().enumerate() {
            if codeword_length == 0 {
                continue;
            }
            cnt += 1;
            last_valid_idx = Some(i);
            if !insert_arena(&mut nodes, 0, i as u32, codeword_length) {
                r#try!(Err(HuffmanError::Overspecified)) /* Overspecified, can't be put into tree */
            }
        }

        // Single entry codebook special handling
        if cnt == 1 {
            let decoded = last_valid_idx.unwrap();
            let encoded_len = codebook_codeword_lengths[decoded];
            if encoded_len == 1 {
                // Return a vorbis tree that returns decoded for any single bit input
                let packed = (1u32 << 24) | (decoded as u32 & PAYLOAD_MASK);
                return Ok(VorbisHuffmanTree {
                    desc_prog: vec![1u32 << 31, 3, 3, decoded as u32],
                    unrolled_entries: [packed; 256],
                });
            } else {
                // Single entry codebooks must have 1 as their only length entry
                r#try!(Err(HuffmanError::InvalidSingleEntry))
            }
        }

        if !nodes[0].even_childs {
            r#try!(Err(HuffmanError::Underpopulated)); /* Underpopulated */
        }

        // Second step: generate the actual desc_prog by pre_order traversal.
        let mut desc_prog = Vec::with_capacity(cnt.saturating_mul(4));
        fn traverse(nodes: &[HuffNode], idx: usize, desc_prog: &mut Vec<u32>) -> u32 {
            let tree = &nodes[idx];
            let cur_pos = desc_prog.len() as u32;
            let has_children = tree.l != NONE_NODE || tree.r != NONE_NODE;

            let entry = ((has_children as u32) << 31) | tree.payload.unwrap_or(0);
            desc_prog.push(entry);

            if has_children {
                desc_prog.push(0);
                desc_prog.push(0);
                desc_prog[cur_pos as usize + 1] = traverse(nodes, tree.l as usize, desc_prog);
                desc_prog[cur_pos as usize + 2] = traverse(nodes, tree.r as usize, desc_prog);
            }
            cur_pos
        }
        assert_eq!(traverse(&nodes, 0, &mut desc_prog), 0);

        // Third step: generate compact packed 8-bit lookup table.
        let mut unrolled_entries = [0u32; 256];
        fn uroll_traverse(
            nodes: &[HuffNode],
            idx: usize,
            unrolled_entries: &mut [u32; 256],
            prefix: u32,
            prefix_idx: u8,
            desc_prog: &[u32],
            desc_prog_idx: u32,
        ) {
            let tree = &nodes[idx];
            let has_children = tree.l != NONE_NODE || tree.r != NONE_NODE;

            if has_children {
                if prefix_idx == 8 {
                    unrolled_entries[prefix as usize] = HINT_FLAG | desc_prog_idx;
                } else {
                    uroll_traverse(
                        nodes,
                        tree.l as usize,
                        unrolled_entries,
                        prefix,
                        prefix_idx + 1,
                        desc_prog,
                        desc_prog[desc_prog_idx as usize + 1],
                    );
                    uroll_traverse(
                        nodes,
                        tree.r as usize,
                        unrolled_entries,
                        prefix | (1 << prefix_idx),
                        prefix_idx + 1,
                        desc_prog,
                        desc_prog[desc_prog_idx as usize + 2],
                    );
                }
            } else {
                let payload = tree.payload.unwrap();
                debug_assert!(payload <= PAYLOAD_MASK);
                let packed = (u32::from(prefix_idx) << 24) | (payload & PAYLOAD_MASK);
                let it = 1usize << prefix_idx;
                let mut i = prefix as usize;
                for _ in 0..(1u16 << (8 - prefix_idx)) {
                    unrolled_entries[i] = packed;
                    i += it;
                }
            }
        }
        if cnt > 0 {
            uroll_traverse(&nodes, 0, &mut unrolled_entries, 0, 0, &desc_prog, 0);
        }

        // Now we are done, return the result
        return Ok(VorbisHuffmanTree {
            desc_prog,
            unrolled_entries,
        });
    }

    /// Returns an iterator over this tree.
    #[inline(always)]
    pub fn iter<'l>(&'l self) -> VorbisHuffmanIter<'l> {
        VorbisHuffmanIter {
            desc_prog: &self.desc_prog,
            pos: 0,
        }
    }

    /// Direct register-window decode when at least 32 valid bits are present in `bits` (LSB-first).
    /// Returns `(bits_consumed, payload)`.
    #[inline(always)]
    pub fn decode_u64_window(&self, mut bits: u64) -> (usize, u32) {
        let entry = self.unrolled_entries[(bits & 0xff) as usize];
        if (entry as i32) > 0 {
            return ((entry >> 24) as usize, entry & PAYLOAD_MASK);
        }
        let desc_prog = self.desc_prog.as_slice();
        let (mut pos, mut consumed) = if (entry & HINT_FLAG) != 0 {
            bits >>= 8;
            ((entry & !HINT_FLAG) as usize, 8usize)
        } else {
            (0usize, 0usize)
        };
        loop {
            pos = desc_prog[pos + 1 + ((bits & 1) as usize)] as usize;
            bits >>= 1;
            consumed += 1;
            let child = desc_prog[pos];
            if (child as i32) >= 0 {
                return (consumed, child);
            }
        }
    }

    /// Fast-path lookup for a full 8-bit peek.
    #[inline(always)]
    pub fn lookup_byte<'l>(&'l self, peeked_byte: u8) -> PeekedDataLookupResult<'l> {
        use self::PeekedDataLookupResult::*;
        let entry = self.unrolled_entries[peeked_byte as usize];
        if (entry as i32) > 0 {
            PayloadFound((entry >> 24) as u8, entry & PAYLOAD_MASK)
        } else if (entry & HINT_FLAG) != 0 {
            Iter(
                8,
                VorbisHuffmanIter {
                    desc_prog: &self.desc_prog,
                    pos: entry & !HINT_FLAG,
                },
            )
        } else {
            Iter(
                0,
                VorbisHuffmanIter {
                    desc_prog: &self.desc_prog,
                    pos: 0,
                },
            )
        }
    }

    /// Resolves a given number of peeked bits.
    ///
    /// Returns whether the data given is enough to uniquely identify a
    /// tree element, or whether only an iterator that's progressed by
    /// a given amount can be returned. Also, info is returned about how
    /// far the reader can be advanced.
    #[inline(always)]
    pub fn lookup_peeked_data<'l>(
        &'l self,
        bit_count: u8,
        peeked_data: u32,
    ) -> PeekedDataLookupResult<'l> {
        if bit_count > 8 {
            panic!("Bit count {} larger than allowed 8", bit_count);
        }
        use self::PeekedDataLookupResult::*;
        let entry = self.unrolled_entries[peeked_data as usize];
        if (entry as i32) > 0 {
            let cnt_to_remove = (entry >> 24) as u8;
            if cnt_to_remove <= bit_count {
                return PayloadFound(cnt_to_remove, entry & PAYLOAD_MASK);
            }
        } else if (entry & HINT_FLAG) != 0 && bit_count == 8 {
            return Iter(
                8,
                VorbisHuffmanIter {
                    desc_prog: &self.desc_prog,
                    pos: entry & !HINT_FLAG,
                },
            );
        }
        Iter(
            0,
            VorbisHuffmanIter {
                desc_prog: &self.desc_prog,
                pos: 0,
            },
        )
    }
}

/// Iterator on the Huffman tree
pub struct VorbisHuffmanIter<'a> {
    desc_prog: &'a [u32],
    pos: u32,
}

impl<'a> VorbisHuffmanIter<'a> {
    /// Iterate one level deeper inside the tree.
    /// Returns `Some(p)` if it encounters a leaf with a payload p,
    /// None if it only processed an inner node.
    ///
    /// Inner nodes don't carry payloads in huffman trees.
    ///
    /// If this function encounters a leaf, it automatically resets
    /// the iterator to its starting state.
    ///
    /// # Panics
    ///
    /// Panics if the vorbis huffman treee is empty. It has to be found out
    /// what to do if the huffman tree is empty, whether to reject the stream,
    /// or whether to do sth else. Finding this out is a TODO.
    #[inline(always)]
    pub fn next(&mut self, bit: bool) -> Option<u32> {
        self.pos = self.desc_prog[self.pos as usize + 1 + bit as usize];
        let child = self.desc_prog[self.pos as usize];
        if (child & (1u32 << 31)) != 0 {
            None
        } else {
            self.pos = 0;
            Some(child)
        }
    }
}

#[cfg(test)]
impl VorbisHuffmanTree {
    fn iter_test(&self, path: u32, path_len: u8, expected_val: u32) {
        let mut itr = self.iter();
        for i in 1..path_len {
            assert_eq!(itr.next((path & (1 << (path_len - i))) != 0), None);
        }
        assert_eq!(itr.next((path & 1) != 0), Some(expected_val));
    }
}

#[test]
fn test_huffman_tree() {
    // Official example from the vorbis spec section 3.2.1
    let tree = VorbisHuffmanTree::load_from_array(&[2, 4, 4, 4, 4, 2, 3, 3]).unwrap();

    tree.iter_test(0b00, 2, 0);
    tree.iter_test(0b0100, 4, 1);
    tree.iter_test(0b0101, 4, 2);
    tree.iter_test(0b0110, 4, 3);
    tree.iter_test(0b0111, 4, 4);
    tree.iter_test(0b10, 2, 5);
    tree.iter_test(0b110, 3, 6);
    tree.iter_test(0b111, 3, 7);

    // Some other example
    // we mostly test the length (max 32) here
    VorbisHuffmanTree::load_from_array(&[
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 32,
    ])
    .unwrap();
}

#[test]
fn test_issue_8() {
    // regression test for issue 8
    // make sure that it doesn't panic.
    let _ = VorbisHuffmanTree::load_from_array(&[0; 625]);
}

#[test]
fn test_under_over_spec() {
    // All trees base on the official example from the vorbis spec section 3.2.1
    // but with modifications to under- or overspecify them

    // underspecified
    let tree = VorbisHuffmanTree::load_from_array(&[2, 4, 4, 4, 4, 2, 3 /*, 3*/]);
    assert!(tree.is_err());

    // underspecified
    let tree = VorbisHuffmanTree::load_from_array(&[2, 4, 4, 4, /*4,*/ 2, 3, 3]);
    assert!(tree.is_err());

    // overspecified
    let tree = VorbisHuffmanTree::load_from_array(&[2, 4, 4, 4, 4, 2, 3, 3 /*]*/, 3]);
    assert!(tree.is_err());
}

#[test]
fn test_single_entry_huffman_tree() {
    // Special testing for single entry codebooks, as required by the vorbis spec
    let tree = VorbisHuffmanTree::load_from_array(&[1]).unwrap();
    tree.iter_test(0b0, 1, 0);
    tree.iter_test(0b1, 1, 0);

    let tree = VorbisHuffmanTree::load_from_array(&[0, 0, 1, 0]).unwrap();
    tree.iter_test(0b0, 1, 2);
    tree.iter_test(0b1, 1, 2);

    let tree = VorbisHuffmanTree::load_from_array(&[2]);
    assert!(tree.is_err());
}

#[test]
fn test_unordered_huffman_tree() {
    // Reordered the official example from the vorbis spec section 3.2.1
    //
    // Ensuring that unordered huffman trees work as well is important
    // because the spec does not disallow them, and unordered
    // huffman trees appear in "the wild".
    let tree = VorbisHuffmanTree::load_from_array(&[2, 4, 4, 2, 4, 4, 3, 3]).unwrap();

    tree.iter_test(0b00, 2, 0);
    tree.iter_test(0b0100, 4, 1);
    tree.iter_test(0b0101, 4, 2);
    tree.iter_test(0b10, 2, 3);
    tree.iter_test(0b0110, 4, 4);
    tree.iter_test(0b0111, 4, 5);
    tree.iter_test(0b110, 3, 6);
    tree.iter_test(0b111, 3, 7);
}

#[test]
fn test_extracted_huffman_tree() {
    // Extracted from a real-life vorbis file.
    VorbisHuffmanTree::load_from_array(&[
        5, 6, 11, 11, 11, 11, 10, 10, 12, 11, 5, 2, 11, 5, 6, 6, 7, 9, 11, 13, 13, 10, 7, 11, 6, 7,
        8, 9, 10, 12, 11, 5, 11, 6, 8, 7, 9, 11, 14, 15, 11, 6, 6, 8, 4, 5, 7, 8, 10, 13, 10, 5, 7,
        7, 5, 5, 6, 8, 10, 11, 10, 7, 7, 8, 6, 5, 5, 7, 9, 9, 11, 8, 8, 11, 8, 7, 6, 6, 7, 9, 12,
        11, 10, 13, 9, 9, 7, 7, 7, 9, 11, 13, 12, 15, 12, 11, 9, 8, 8, 8,
    ])
    .unwrap();
}
