MPICC  ?= mpicc
CFLAGS ?= -O2 -Wall
BIN    := bin
PROGS  := matvec_rows matvec_cols scatter_gather

.PHONY: all clean

all: $(addprefix $(BIN)/,$(PROGS))

$(BIN)/%: src/%.c | $(BIN)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN):
	mkdir -p $(BIN)

clean:
	rm -rf $(BIN)
