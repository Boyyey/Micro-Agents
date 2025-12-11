CC=gcc
CFLAGS=-std=c11 -Wall -Wextra -Iinclude
LDFLAGS=
LIBS=

SRC=src/tiny_transformer.c src/micro_agent.c src/main.c
OBJ=$(SRC:.c=.o)

micro_agents: $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDFLAGS) $(LIBS)

clean:
	rm -f $(OBJ) micro_agents

.PHONY: clean
