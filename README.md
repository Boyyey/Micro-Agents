# Micro-Agents: Swarm Intelligence with Tiny Sub-LLMs

Micro-Agents is an experimental research prototype that replaces a single large language model with a swarm of tiny (~50 KB) transformer micro-models written entirely in C. Each micro-agent specializes in a distinct cognitive function, exchanges structured messages through a coordination layer, and collectively pursues safer, more controllable decisions.

## Key Ideas

- **Tiny Transformer Core**: A compact single-layer transformer (16-d hidden size) compiled into only a few kilobytes per agent.
- **Specialized Roles**: Agents are seeded with domain priors (memory, logic, ethics, summarization, retrieval, planning, generalist).
- **Messaging Protocol**: Agents broadcast signed scalar votes plus semantic embeddings through a deterministic gossip loop.
- **Coordination Algorithm**: Reliability-weighted consensus merges votes over multiple rounds, contrasting the swarm against a monolithic baseline.
- **Benchmarks**: Built-in policy scenarios evaluate whether 10 micro-models outperform a single larger model.

## Repository Layout

```
.
├── include/
│   ├── micro_agent.h         # Messaging protocol + coordination API
│   └── tiny_transformer.h    # Tiny transformer declaration
├── src/
│   ├── main.c                # CLI demo + benchmarking harness
│   ├── micro_agent.c         # Agent roles, protocol, coordination, benchmarks
│   └── tiny_transformer.c    # Minimal transformer implementation
├── paper/
│   └── micro_agents.tex      # Research paper (LaTeX)
├── CMakeLists.txt
├── Makefile
├── LICENSE (MIT)
└── README.md
```

## Building

### CMake
```bash
cmake -S . -B build
cmake --build build
./build/micro_agents_cli
```

### Make
```bash
make
./micro_agents
```

Both flows produce a CLI binary that prints a sample swarm vs monolith decision followed by benchmark statistics.

## Running Benchmarks

Benchmarks run automatically from `main.c`. To run repeatedly and capture averages, wrap the binary:
```bash
for i in {1..10}; do ./micro_agents; done
```
(Use PowerShell or batch equivalents on Windows.)

## Paper

The LaTeX paper (`paper/micro_agents.tex`) documents architecture, protocol design, coordination algorithm, and benchmark methodology. Compile with:
```bash
cd paper
pdflatex micro_agents.tex
```

## License

MIT © 2025 AmirHosseinRasti
