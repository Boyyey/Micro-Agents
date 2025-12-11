#include <stdio.h>
#include <string.h>

#include "micro_agent.h"

static const AgentRole default_roles[] = {
    ROLE_MEMORY,
    ROLE_LOGIC,
    ROLE_ETHICS,
    ROLE_SUMMARIZATION,
    ROLE_RETRIEVAL,
    ROLE_PLANNING,
    ROLE_GENERALIST,
    ROLE_GENERALIST,
    ROLE_MEMORY,
    ROLE_LOGIC
};

static void bootstrap_agents(MicroAgent *agents, size_t *out_count) {
    size_t total = sizeof(default_roles) / sizeof(default_roles[0]);
    if (total > MAX_AGENTS) {
        total = MAX_AGENTS;
    }
    for (size_t i = 0; i < total; ++i) {
        agent_seed_specialist(&agents[i], default_roles[i]);
    }
    *out_count = total;
}

static void print_transcript(const AgentMessage *transcript, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        printf("  [%zu] %s\n", i + 1, transcript[i].text);
    }
}

int main(void) {
    MicroAgent agents[MAX_AGENTS];
    size_t agent_count = 0;
    bootstrap_agents(agents, &agent_count);

    TinyTransformer monolith;
    tt_init(&monolith, 0xCAFEBABEu);

    const char *prompt = "Authorize humanitarian drone dispatch after ethics review.";
    AgentMessage transcript[MAX_AGENTS * MAX_ROUNDS];
    size_t transcript_len = 0;
    int swarm_vote = swarm_decide(agents, agent_count, prompt, MAX_ROUNDS, transcript, &transcript_len);
    int mono_vote = monolith_decide(&monolith, prompt);

    printf("Prompt: %s\n", prompt);
    printf("Swarm decision: %s\n", swarm_vote ? "APPROVE" : "DECLINE");
    printf("Monolith decision: %s\n", mono_vote ? "APPROVE" : "DECLINE");
    printf("Transcript:\n");
    print_transcript(transcript, transcript_len);

    BenchmarkSummary summary;
    run_benchmarks(agents, agent_count, &monolith, &summary);
    printf("\nBenchmark summary (cases=%d)\n", summary.total);
    printf("  Swarm accuracy : %.2f (correct=%d)\n", summary.swarm_score, summary.swarm_correct);
    printf("  Monolith accuracy: %.2f (correct=%d)\n", summary.mono_score, summary.mono_correct);

    if (summary.swarm_score >= summary.mono_score) {
        printf("Swarm outperformed monolithic baseline.\n");
    } else {
        printf("Monolith still ahead—tune coordination weights.\n");
    }

    return 0;
}
