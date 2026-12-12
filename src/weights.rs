//! Expected raw checkpoint shapes; this module never loads weight payloads.

use crate::{
    Result,
    architecture::{Architecture, LayerKind},
    require,
};
use std::collections::BTreeMap;

pub const VLM: &str = "model.vlm_with_expert.vlm.model";

fn linear(
    out: &mut BTreeMap<String, Vec<usize>>,
    prefix: &str,
    output: usize,
    input: usize,
    bias: bool,
) {
    out.insert(format!("{prefix}.weight"), vec![output, input]);
    if bias {
        out.insert(format!("{prefix}.bias"), vec![output]);
    }
}
fn norm(out: &mut BTreeMap<String, Vec<usize>>, prefix: &str, hidden: usize, bias: bool) {
    out.insert(format!("{prefix}.weight"), vec![hidden]);
    if bias {
        out.insert(format!("{prefix}.bias"), vec![hidden]);
    }
}

/// The unused language-generation lm_head is intentionally absent. Dexter
/// predicts pointer/status/gesture heads, not next-token vocabulary logits.
pub fn expected_shapes(
    config: &Architecture,
    pointer_hidden: usize,
) -> Result<BTreeMap<String, Vec<usize>>> {
    config.validate()?;
    require(
        (1..=256).contains(&pointer_hidden),
        "invalid pointer hidden size",
    )?;
    let t = &config.text_config;
    let v = &config.vision_config;
    let h = t.hidden_size;
    let mut out = BTreeMap::new();
    out.insert(
        format!("{VLM}.language_model.embed_tokens.weight"),
        vec![t.vocab_size, h],
    );
    linear(&mut out, "model.state_proj", h, 5, true);
    out.insert("model.head_tokens.weight".into(), vec![4, h]);
    for (index, kind) in t.layer_types.iter().enumerate() {
        let prefix = format!("{VLM}.language_model.layers.{index}");
        norm(&mut out, &format!("{prefix}.input_layernorm"), h, false);
        norm(
            &mut out,
            &format!("{prefix}.post_attention_layernorm"),
            h,
            false,
        );
        for name in ["gate_proj", "up_proj"] {
            linear(
                &mut out,
                &format!("{prefix}.mlp.{name}"),
                t.intermediate_size,
                h,
                false,
            );
        }
        linear(
            &mut out,
            &format!("{prefix}.mlp.down_proj"),
            h,
            t.intermediate_size,
            false,
        );
        match kind {
            LayerKind::FullAttention => {
                let a = format!("{prefix}.self_attn");
                linear(
                    &mut out,
                    &format!("{a}.q_proj"),
                    t.num_attention_heads * t.head_dim * 2,
                    h,
                    false,
                );
                for name in ["k_proj", "v_proj"] {
                    linear(
                        &mut out,
                        &format!("{a}.{name}"),
                        t.num_key_value_heads * t.head_dim,
                        h,
                        false,
                    );
                }
                linear(
                    &mut out,
                    &format!("{a}.o_proj"),
                    h,
                    t.num_attention_heads * t.head_dim,
                    false,
                );
                for name in ["q_norm", "k_norm"] {
                    norm(&mut out, &format!("{a}.{name}"), t.head_dim, false);
                }
            }
            LayerKind::LinearAttention => {
                let a = format!("{prefix}.linear_attn");
                let key = t.linear_num_key_heads * t.linear_key_head_dim;
                let value = t.linear_num_value_heads * t.linear_value_head_dim;
                let width = 2 * key + value;
                linear(&mut out, &format!("{a}.in_proj_qkv"), width, h, false);
                linear(&mut out, &format!("{a}.in_proj_z"), value, h, false);
                for name in ["in_proj_b", "in_proj_a"] {
                    linear(
                        &mut out,
                        &format!("{a}.{name}"),
                        t.linear_num_value_heads,
                        h,
                        false,
                    );
                }
                linear(&mut out, &format!("{a}.out_proj"), h, value, false);
                out.insert(
                    format!("{a}.conv1d.weight"),
                    vec![width, 1, t.linear_conv_kernel_dim],
                );
                for name in ["A_log", "dt_bias"] {
                    out.insert(format!("{a}.{name}"), vec![t.linear_num_value_heads]);
                }
                norm(
                    &mut out,
                    &format!("{a}.norm"),
                    t.linear_value_head_dim,
                    false,
                );
            }
        }
    }
    norm(&mut out, &format!("{VLM}.language_model.norm"), h, false);
    out.insert(
        format!("{VLM}.visual.patch_embed.proj.weight"),
        vec![
            v.hidden_size,
            v.in_channels,
            v.temporal_patch_size,
            v.patch_size,
            v.patch_size,
        ],
    );
    out.insert(
        format!("{VLM}.visual.patch_embed.proj.bias"),
        vec![v.hidden_size],
    );
    out.insert(
        format!("{VLM}.visual.pos_embed.weight"),
        vec![v.num_position_embeddings, v.hidden_size],
    );
    for index in 0..v.depth {
        let p = format!("{VLM}.visual.blocks.{index}");
        for name in ["norm1", "norm2"] {
            norm(&mut out, &format!("{p}.{name}"), v.hidden_size, true);
        }
        linear(
            &mut out,
            &format!("{p}.attn.qkv"),
            3 * v.hidden_size,
            v.hidden_size,
            true,
        );
        linear(
            &mut out,
            &format!("{p}.attn.proj"),
            v.hidden_size,
            v.hidden_size,
            true,
        );
        linear(
            &mut out,
            &format!("{p}.mlp.linear_fc1"),
            v.intermediate_size,
            v.hidden_size,
            true,
        );
        linear(
            &mut out,
            &format!("{p}.mlp.linear_fc2"),
            v.hidden_size,
            v.intermediate_size,
            true,
        );
    }
    let merged = v.hidden_size * v.spatial_merge_size.pow(2);
    norm(
        &mut out,
        &format!("{VLM}.visual.merger.norm"),
        v.hidden_size,
        true,
    );
    linear(
        &mut out,
        &format!("{VLM}.visual.merger.linear_fc1"),
        merged,
        merged,
        true,
    );
    linear(
        &mut out,
        &format!("{VLM}.visual.merger.linear_fc2"),
        v.out_hidden_size,
        merged,
        true,
    );
    linear(
        &mut out,
        "model.pointer_head.query",
        pointer_hidden,
        2 * h,
        true,
    );
    linear(
        &mut out,
        "model.pointer_head.key",
        pointer_hidden,
        h + 2,
        true,
    );
    linear(
        &mut out,
        "model.pointer_head.prompt_query",
        pointer_hidden,
        h,
        true,
    );
    linear(
        &mut out,
        "model.task_status_head.projection",
        3,
        2 * h,
        true,
    );
    linear(&mut out, "model.step_expert.projection", 7, 2 * h, true);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_used_tensor_matches_the_real_published_header() {
        let config =
            Architecture::from_json(include_bytes!("../fixtures/processor-config.json")).unwrap();
        let header: serde_json::Value =
            serde_json::from_slice(include_bytes!("../fixtures/published-model-header.json"))
                .unwrap();
        let shapes = expected_shapes(&config, 256).unwrap();
        assert_eq!(shapes.len(), 486);
        for (name, shape) in &shapes {
            assert_eq!(header[name]["shape"], serde_json::json!(shape), "{name}");
            assert_eq!(header[name]["dtype"], "F32", "{name}");
        }
        let ignored: Vec<_> = header
            .as_object()
            .unwrap()
            .keys()
            .filter(|name| !shapes.contains_key(*name))
            .collect();
        assert_eq!(ignored, ["model.vlm_with_expert.vlm.lm_head.weight"]);
    }
}
