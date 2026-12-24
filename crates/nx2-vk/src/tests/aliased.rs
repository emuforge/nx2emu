//! Whether blocks of images that have the same memory on the card show the same pixels.

use super::*;
use crate::memory::Purpose;
use crate::record::Garbage;
use crate::targets::change_layout;

/// A block has 128 x 128 pixels of 4 bytes, and each image has 2 x 2 of them.
const SIDE: u32 = 128;
const SIZE: u32 = 2 * SIDE;
const FORMAT: vk::Format = vk::Format::R8G8B8A8_SNORM;
const WHOLE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// An image and its view.
fn image(recorder: &mut Recorder) -> (vk::Image, vk::ImageView) {
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::SAMPLED;
    let info = vk::ImageCreateInfo::default()
        .flags(crate::sparse::FLAGS)
        .image_type(vk::ImageType::TYPE_2D)
        .format(FORMAT)
        .extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage);
    let device = &recorder.gpu.device;
    // SAFETY: the card has the features for the flags, and the image is alive.
    let (image, sparse) = unsafe {
        let image = device.create_image(&info, None).unwrap();
        (image, device.get_image_sparse_memory_requirements(image))
    };
    let block = sparse[0].format_properties.image_granularity;
    assert_eq!([block.width, block.height, block.depth], [SIDE, SIDE, 1]);
    assert!(sparse[0].image_mip_tail_first_lod >= 1, "the level is not in the tail");
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(FORMAT)
        .subresource_range(WHOLE);
    // SAFETY: the image is alive.
    (image, unsafe { device.create_image_view(&info, None).unwrap() })
}

/// Draws one colour over rectangles: left, top, width, height.
fn draw(recorder: &mut Recorder, view: vk::ImageView, rects: Vec<([u32; 4], [i8; 4])>) {
    let extent = vk::Extent2D { width: SIZE, height: SIZE };
    recorder
        .push(move |on| {
            let attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent })
                .layer_count(1)
                .color_attachments(&attachments);
            let device = &on.gpu.device;
            // SAFETY: the image lives until the commands are done, and is in this layout.
            unsafe {
                device.cmd_begin_rendering(on.commands, &info);
                for ([x, y, width, height], colour) in rects {
                    let float32 = colour.map(|part| f32::from(part) / 127.0);
                    let clear = vk::ClearAttachment::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32 } });
                    let rect = vk::ClearRect {
                        rect: vk::Rect2D {
                            offset: vk::Offset2D { x: x as i32, y: y as i32 },
                            extent: vk::Extent2D { width, height },
                        },
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    device.cmd_clear_attachments(on.commands, &[clear], &[rect]);
                }
                device.cmd_end_rendering(on.commands);
            }
        })
        .unwrap();
}

fn pixels(recorder: &mut Recorder, image: vk::Image) -> Vec<[i8; 4]> {
    use vk::ImageLayout as L;
    let (drawn, read) = (L::COLOR_ATTACHMENT_OPTIMAL, L::TRANSFER_SRC_OPTIMAL);
    let colour = vk::ImageAspectFlags::COLOR;
    let bytes = recorder.read_back(u64::from(SIZE * SIZE * 4), |recorder, to| {
        change_layout(recorder, image, colour, drawn, read)?;
        let copy = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default().aspect_mask(colour).layer_count(1),
            )
            .image_extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 });
        recorder.copy_from_image(image, to, vec![copy])?;
        change_layout(recorder, image, colour, read, drawn)
    });
    bytes.unwrap().as_chunks::<4>().0.iter().map(|pixel| pixel.map(|byte| byte as i8)).collect()
}

#[test]
fn places_with_the_same_memory_show_the_same_pixels() {
    each_card(&[], |bench| {
        let mut inner = lock(&bench.renderer.inner);
        let recorder = &mut inner.recorder;
        assert!(recorder.gpu.sparse.is_some(), "the card has blocks that share memory");
        let images = [image(recorder), image(recorder)];
        // SAFETY: the image is alive.
        let needs = unsafe { recorder.gpu.device.get_image_memory_requirements(images[0].0) };
        let needs = vk::MemoryRequirements { size: needs.alignment, ..needs };
        let parts = [(); 2].map(|()| recorder.memory.take(needs, Purpose::Card, true).unwrap());
        // Which memory each block has, row by row: the first one repeats sideways, and the other one downwards.
        let of = [[0, 0, 1, 1], [0, 1, 0, 1]];
        for ((image, _), of) in images.iter().zip(of) {
            let binds = of.iter().enumerate().map(|(block, &part): (usize, &usize)| {
                let (x, y) = ((block as u32 % 2 * SIDE) as i32, (block as u32 / 2 * SIDE) as i32);
                vk::SparseImageMemoryBind::default()
                    .subresource(vk::ImageSubresource {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        ..Default::default()
                    })
                    .offset(vk::Offset3D { x, y, z: 0 })
                    .extent(vk::Extent3D { width: SIDE, height: SIDE, depth: 1 })
                    .memory(parts[part].memory)
                    .memory_offset(parts[part].offset)
            });
            recorder.bind(*image, binds.collect(), Vec::new(), false).unwrap();
            let (from, to) =
                (vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            change_layout(recorder, *image, vk::ImageAspectFlags::COLOR, from, to).unwrap();
        }
        let mut model = [[[0; 4]; (SIDE * SIDE) as usize]; 2];
        let place = |at: usize, x: u32, y: u32| {
            let part = of[at][(y / SIDE * 2 + x / SIDE) as usize];
            (part, (y % SIDE * SIDE + x % SIDE) as usize)
        };
        draw(recorder, images[0].1, vec![([0, 0, SIZE, SIZE], [0; 4])]);
        let mut random = Random(11);
        let mut crossed = 0;
        for step in 0..60 {
            // At most as large as a block, so that a draw never writes the same memory twice.
            let at = random.next(2) as usize;
            let [width, height] = [(); 2].map(|()| 1 + random.next(SIDE));
            let [x, y] = [width, height].map(|size| random.next(SIZE - size + 1));
            let colour = std::array::from_fn(|_| (random.next(255) as i32 - 127) as i8);
            crossed += u32::from(x / SIDE != (x + width - 1) / SIDE);
            recorder.full_barrier().unwrap();
            draw(recorder, images[at].1, vec![([x, y, width, height], colour)]);
            for y in y..y + height {
                for x in x..x + width {
                    let (part, pixel) = place(at, x, y);
                    model[part][pixel] = colour;
                }
            }
            if step % 4 != 3 {
                continue;
            }
            for (at, (image, _)) in images.iter().enumerate() {
                recorder.full_barrier().unwrap();
                let seen = pixels(recorder, *image);
                let wrong = (0..SIZE * SIZE).find(|pixel| {
                    let (part, there) = place(at, pixel % SIZE, pixel / SIZE);
                    seen[*pixel as usize] != model[part][there]
                });
                assert_eq!(wrong, None, "step {step}, image {at}: a pixel that is not the model's");
            }
        }
        assert!(crossed > 10, "{crossed}");
        // One rendering writes all of the memory in stripes over the edges, neighbours of which are in the same block but at
        // other places of the image, and nothing waits between them. The A750 loses up to 3 pixels beside a border between
        // two places that is not at a multiple of 4: it writes 4 x 4 pixels at once, and each place has its own copy of them
        // until a barrier.
        for step in 0..40 {
            let at = random.next(2) as usize;
            let mut rects = Vec::new();
            // The image that repeats sideways has stripes across, from any column on, and the other one downwards.
            let from = random.next(SIDE / 4) * 4;
            let mut start = 0;
            while start < SIDE {
                let width = (4 + 4 * random.next(3)).min(SIDE - start);
                let colour = std::array::from_fn(|_| (random.next(255) as i32 - 127) as i8);
                rects.push(match at {
                    0 => ([from + start, 0, width, SIZE], colour),
                    _ => ([0, from + start, SIZE, width], colour),
                });
                start += width;
            }
            // Any order.
            (1..rects.len()).rev().for_each(|i| rects.swap(i, random.next(i as u32 + 1) as usize));
            for &([x, y, width, height], colour) in &rects {
                for (y, x) in (y..y + height).flat_map(|y| (x..x + width).map(move |x| (y, x))) {
                    let (part, pixel) = place(at, x, y);
                    model[part][pixel] = colour;
                }
            }
            recorder.full_barrier().unwrap();
            draw(recorder, images[at].1, rects);
            for (at, (image, _)) in images.iter().enumerate() {
                recorder.full_barrier().unwrap();
                let seen = pixels(recorder, *image);
                let wrong = (0..SIZE * SIZE).filter(|pixel| {
                    let (part, there) = place(at, pixel % SIZE, pixel / SIZE);
                    seen[*pixel as usize] != model[part][there]
                });
                assert_eq!(wrong.count(), 0, "stripes {step}, image {at}: pixels that are wrong");
            }
        }
        for (image, view) in images {
            recorder.retire(Garbage::Image(image, vec![view], Vec::new()));
        }
        parts.into_iter().for_each(|part| recorder.retire(Garbage::Part(part)));
    });
}
