#ifndef TINY_TRANSFORMER_H
#define TINY_TRANSFORMER_H

#include <stddef.h>

#define TT_VOCAB_SIZE 96
#define TT_MAX_SEQ_LEN 64
#define TT_D_MODEL 16
#define TT_D_FF 32

typedef struct {
    float tok_embeddings[TT_VOCAB_SIZE * TT_D_MODEL];
    float pos_embeddings[TT_MAX_SEQ_LEN * TT_D_MODEL];
    float w_q[TT_D_MODEL * TT_D_MODEL];
    float w_k[TT_D_MODEL * TT_D_MODEL];
    float w_v[TT_D_MODEL * TT_D_MODEL];
    float w_o[TT_D_MODEL * TT_D_MODEL];
    float w_ff1[TT_D_MODEL * TT_D_FF];
    float b_ff1[TT_D_FF];
    float w_ff2[TT_D_FF * TT_D_MODEL];
    float b_ff2[TT_D_MODEL];
} TinyTransformer;

void tt_init(TinyTransformer *tt, unsigned int seed);
size_t tt_tokenize(const char *text, int *tokens, size_t max_tokens);
void tt_forward(const TinyTransformer *tt, const int *tokens, size_t len, float *out_vector);
void tt_encode_text(const TinyTransformer *tt, const char *text, float *out_vector);

#endif
