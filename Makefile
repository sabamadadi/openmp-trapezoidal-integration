CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
OMPFLAGS ?= -fopenmp
LDLIBS ?= -lm
TARGET := trapezoid_openmp
SOURCE := trapezoid_openmp.c

.PHONY: all clean debug test quick plots

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(SOURCE) -o $(TARGET) $(LDLIBS)

debug: CFLAGS := -O0 -g3 -std=c11 -Wall -Wextra -Wpedantic -fsanitize=undefined

debug: clean $(TARGET)

clean:
	rm -f $(TARGET)
	rm -rf results/*.csv results/*.txt figures/*.png

test: $(TARGET)
	./$(TARGET) --mode serial --n 100000 --repeats 2 --warmup 0
	./$(TARGET) --mode reduction --n 100000 --threads 4 --repeats 2 --warmup 0
	./$(TARGET) --mode local --n 100000 --threads 4 --repeats 2 --warmup 0
	./$(TARGET) --mode critical --n 10000 --threads 4 --repeats 1 --warmup 0
	./$(TARGET) --mode race --n 100000 --threads 4 --repeats 1 --warmup 0

quick: $(TARGET)
	python3 run_experiments.py --profile quick

plots:
	python3 plot_results.py --results-dir results --figures-dir figures
