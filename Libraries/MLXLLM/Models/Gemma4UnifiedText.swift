//
//  Gemma4UnifiedText.swift
//  mlx-swift-lm
//
//  Gemma 4 "Unified" (encoder-free multimodal, e.g. gemma-4-12B): the language
//  tower is a standard dense Gemma 4 text decoder nested under `text_config`,
//  with weights namespaced under `language_model.` and lightweight vision/audio
//  embedder tensors the text model doesn't use. This shim lets the existing
//  `Gemma4TextModel` host the `gemma4_unified` model_type unchanged.

import Foundation
import MLX
import MLXLMCommon

/// Configuration for the `"gemma4_unified"` model_type. Pulls the nested
/// `text_config` and reuses `Gemma4TextConfiguration` verbatim.
public struct Gemma4UnifiedConfiguration: Codable, Sendable {
    public let textConfig: Gemma4TextConfiguration

    enum CodingKeys: String, CodingKey {
        case textConfig = "text_config"
    }
}

/// `Gemma4TextModel` hosting a "Unified" checkpoint AS the top-level model.
///
/// The unified-specific weight handling lives HERE, not in
/// `Gemma4TextModel.sanitize`, because the `language_model.` prefix is only
/// removable when the text model is the root of the module tree. In the
/// `gemma4` multimodal models (E2B/E4B), `Gemma4Model` nests the text tower
/// under a child module literally named `language_model` and delegates
/// sanitize to it with the prefix intact — stripping it unconditionally there
/// breaks E2B/E4B weight binding (`keyNotFound: language_model.model.…`).
public final class Gemma4UnifiedTextModel: Gemma4TextModel {

    public override func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized = [String: MLXArray]()
        for (k, v) in weights {
            // Drop the unified wrapper's multimodal embedders — the text
            // decoder has no modules for them.
            if k.hasPrefix("vision_embedder")
                || k.hasPrefix("embed_vision")
                || k.hasPrefix("embed_audio")
            {
                continue
            }
            // The text tower is the root model here, so the `language_model.`
            // namespace has no corresponding module — strip it.
            var key = k
            if key.hasPrefix("language_model.") {
                key = String(key.dropFirst("language_model.".count))
            }
            sanitized[key] = v
        }
        return super.sanitize(weights: sanitized)
    }
}
