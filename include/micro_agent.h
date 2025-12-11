#ifndef MICRO_AGENT_H
#define MICRO_AGENT_H

#include <stddef.h>

#include "tiny_transformer.h"

#define MAX_MESSAGE_LEN 256
#define MAX_AGENTS 10
#define MAX_ROUNDS 4
#define MAX_DATASET 32

typedef enum {
    ROLE_MEMORY = 0,
    ROLE_LOGIC,
    ROLE_ETHICS,
    ROLE_SUMMARIZATION,
    ROLE_RETRIEVAL,
    ROLE_PLANNING,
    ROLE_GENERALIST
} AgentRole;

typedef struct {
    AgentRole sender;
    AgentRole recipient;
    char text[MAX_MESSAGE_LEN];
    float vector[TT_D_MODEL];
    int vote;
} AgentMessage;

typedef struct {
    AgentRole role;
    TinyTransformer brain;
    float specialist_vector[TT_D_MODEL];
    float reliability;
} MicroAgent;

typedef struct {
    const char *prompt;
    int label; /* 1 = approve, 0 = decline */
} BenchmarkCase;

typedef struct {
    float swarm_score;
    float mono_score;
    int swarm_correct;
    int mono_correct;
    int total;
} BenchmarkSummary;

void agent_seed_specialist(MicroAgent *agent, AgentRole role);
void agent_generate_message(const MicroAgent *agent, const char *prompt, const AgentMessage *context, AgentMessage *out_msg);
int swarm_decide(const MicroAgent *agents, size_t agent_count, const char *prompt, int rounds, AgentMessage *transcript, size_t *transcript_len);
int monolith_decide(const TinyTransformer *brain, const char *prompt);
void run_benchmarks(const MicroAgent *agents, size_t agent_count, const TinyTransformer *mono_brain, BenchmarkSummary *summary);

#endif
