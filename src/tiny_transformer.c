#include "tiny_transformer.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

static float rand_uniform(unsigned int *state) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return ((*state & 0xFFFFFF) / (float)0xFFFFFF) - 0.5f;
}

static void matvec(const float *weights, int rows, int cols, const float *vec, float *out) {
    for (int i = 0; i < rows; ++i) {
        float acc = 0.0f;
        const float *row = weights + i * cols;
        for (int j = 0; j < cols; ++j) {
            acc += row[j] * vec[j];
        }
        out[i] = acc;
    }
}

static void add_inplace(float *dst, const float *src, int len) {
    for (int i = 0; i < len; ++i) {
        dst[i] += src[i];
    }
}

static void scale_inplace(float *vec, float scale, int len) {
    for (int i = 0; i < len; ++i) {
        vec[i] *= scale;
    }
}

void tt_init(TinyTransformer *tt, unsigned int seed) {
    unsigned int state = seed ? seed : 0x12345678u;
    float *params = (float *)tt;
    size_t param_count = sizeof(TinyTransformer) / sizeof(float);
    for (size_t i = 0; i < param_count; ++i) {
        params[i] = rand_uniform(&state) * 0.2f;
    }
}

size_t tt_tokenize(const char *text, int *tokens, size_t max_tokens) {
    size_t len = 0;
    while (*text && len < max_tokens) {
        unsigned char c = (unsigned char)*text++;
        if (c < 32 || c > 127) {
            c = ' ';
        }
        tokens[len++] = (int)(c - 32) % TT_VOCAB_SIZE;
    }
    return len ? len : 1; /* ensure at least one token */
}

void tt_forward(const TinyTransformer *tt, const int *tokens, size_t len, float *out_vector) {
    if (len > TT_MAX_SEQ_LEN) {
        len = TT_MAX_SEQ_LEN;
    }

    float inputs[TT_MAX_SEQ_LEN][TT_D_MODEL];
    memset(inputs, 0, sizeof(inputs));

    for (size_t i = 0; i < len; ++i) {
        const float *tok_emb = tt->tok_embeddings + tokens[i] * TT_D_MODEL;
        const float *pos_emb = tt->pos_embeddings + i * TT_D_MODEL;
        for (int d = 0; d < TT_D_MODEL; ++d) {
            inputs[i][d] = tok_emb[d] + pos_emb[d];
        }
    }

    const float *w_q = tt->w_q;
    const float *w_k = tt->w_k;
    const float *w_v = tt->w_v;

    float q[TT_D_MODEL];
    matvec(w_q, TT_D_MODEL, TT_D_MODEL, inputs[len - 1], q);

    float keys[TT_MAX_SEQ_LEN][TT_D_MODEL];
    float values[TT_MAX_SEQ_LEN][TT_D_MODEL];
    for (size_t i = 0; i < len; ++i) {
        matvec(w_k, TT_D_MODEL, TT_D_MODEL, inputs[i], keys[i]);
        matvec(w_v, TT_D_MODEL, TT_D_MODEL, inputs[i], values[i]);
    }

    float scores[TT_MAX_SEQ_LEN];
    float max_score = -1e9f;
    for (size_t i = 0; i < len; ++i) {
        float dot = 0.0f;
        for (int d = 0; d < TT_D_MODEL; ++d) {
            dot += q[d] * keys[i][d];
        }
        scores[i] = dot / sqrtf((float)TT_D_MODEL);
        if (scores[i] > max_score) {
            max_score = scores[i];
        }
    }

    float denom = 0.0f;
    for (size_t i = 0; i < len; ++i) {
        scores[i] = expf(scores[i] - max_score);
        denom += scores[i];
    }
    float context[TT_D_MODEL] = {0};
    if (denom == 0.0f) {
        denom = 1.0f;
    }
    for (size_t i = 0; i < len; ++i) {
        float weight = scores[i] / denom;
        for (int d = 0; d < TT_D_MODEL; ++d) {
            context[d] += weight * values[i][d];
        }
    }

    float attn_out[TT_D_MODEL];
    matvec(tt->w_o, TT_D_MODEL, TT_D_MODEL, context, attn_out);
    add_inplace(attn_out, inputs[len - 1], TT_D_MODEL);

    float ff1[TT_D_FF];
    matvec(tt->w_ff1, TT_D_FF, TT_D_MODEL, attn_out, ff1);
    for (int i = 0; i < TT_D_FF; ++i) {
        ff1[i] += tt->b_ff1[i];
        if (ff1[i] < 0.0f) {
            ff1[i] = 0.0f;
        }
    }

    float ff2[TT_D_MODEL];
    matvec(tt->w_ff2, TT_D_MODEL, TT_D_FF, ff1, ff2);
    for (int i = 0; i < TT_D_MODEL; ++i) {
        ff2[i] += tt->b_ff2[i];
        ff2[i] += 0.1f * attn_out[i];
    }

    memcpy(out_vector, ff2, sizeof(float) * TT_D_MODEL);
}

void tt_encode_text(const TinyTransformer *tt, const char *text, float *out_vector) {
    int tokens[TT_MAX_SEQ_LEN];
    size_t len = tt_tokenize(text, tokens, TT_MAX_SEQ_LEN);
    tt_forward(tt, tokens, len, out_vector);
    scale_inplace(out_vector, 1.0f / (float)TT_D_MODEL, TT_D_MODEL);
}
