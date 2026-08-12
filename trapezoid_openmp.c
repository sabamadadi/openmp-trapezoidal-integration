#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

typedef enum {
    MODE_SERIAL,
    MODE_REDUCTION,
    MODE_LOCAL,
    MODE_CRITICAL,
    MODE_RACE
} mode_t;

typedef enum {
    SCHED_STATIC,
    SCHED_STATIC1,
    SCHED_DYNAMIC,
    SCHED_GUIDED
} schedule_t;

typedef struct {
    mode_t mode;
    schedule_t schedule;
    long long n;
    int threads;
    int chunk;
    int repeats;
    int warmup;
    double a;
    double b;
    bool csv;
    bool header;
} options_t;

typedef struct {
    double approximation;
    double exact;
    double abs_error;
    double min_time;
    double mean_time;
    double stddev_time;
    double max_time;
    int actual_threads;
} benchmark_t;

static const char *mode_name(mode_t mode) {
    switch (mode) {
        case MODE_SERIAL: return "serial";
        case MODE_REDUCTION: return "reduction";
        case MODE_LOCAL: return "local";
        case MODE_CRITICAL: return "critical";
        case MODE_RACE: return "race";
        default: return "unknown";
    }
}

static const char *schedule_name(schedule_t schedule) {
    switch (schedule) {
        case SCHED_STATIC: return "static";
        case SCHED_STATIC1: return "static1";
        case SCHED_DYNAMIC: return "dynamic";
        case SCHED_GUIDED: return "guided";
        default: return "unknown";
    }
}

static void print_usage(const char *program) {
    fprintf(stderr,
        "Usage: %s [options]\n\n"
        "Required/important options:\n"
        "  --mode serial|reduction|local|critical|race\n"
        "  --n N                    Number of trapezoids (N >= 1)\n"
        "  --threads P              Requested OpenMP threads (P >= 1)\n\n"
        "Optional arguments:\n"
        "  --a A                    Left endpoint (default: 0)\n"
        "  --b B                    Right endpoint (default: pi)\n"
        "  --schedule static|static1|dynamic|guided\n"
        "                           OpenMP loop schedule (default: static)\n"
        "  --chunk K                Chunk size for static/dynamic/guided\n"
        "                           (default: 0 = OpenMP default)\n"
        "  --repeats R              Timed repetitions (default: 5)\n"
        "  --warmup W               Untimed warm-up repetitions (default: 1)\n"
        "  --csv                    Print one CSV row\n"
        "  --header                 Print CSV header before the row\n"
        "  --help                   Show this help\n\n"
        "Implemented integrand: f(x) = sin(x)\n"
        "Exact integral on [a,b]: cos(a) - cos(b)\n\n"
        "Modes:\n"
        "  serial      Pure serial baseline\n"
        "  reduction   Correct and recommended OpenMP reduction\n"
        "  local       Per-thread local sums, merged once with critical\n"
        "  critical    Correct but intentionally slow: critical each iteration\n"
        "  race        Intentionally incorrect shared update without synchronization\n",
        program);
}

static bool parse_long_long(const char *text, long long *value) {
    char *end = NULL;
    errno = 0;
    long long parsed = strtoll(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') return false;
    *value = parsed;
    return true;
}

static bool parse_int(const char *text, int *value) {
    long long parsed = 0;
    if (!parse_long_long(text, &parsed) || parsed < INT_MIN || parsed > INT_MAX) return false;
    *value = (int) parsed;
    return true;
}

static bool parse_double_value(const char *text, double *value) {
    char *end = NULL;
    errno = 0;
    double parsed = strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0' || !isfinite(parsed)) return false;
    *value = parsed;
    return true;
}

static bool parse_mode(const char *text, mode_t *mode) {
    if (strcmp(text, "serial") == 0) *mode = MODE_SERIAL;
    else if (strcmp(text, "reduction") == 0) *mode = MODE_REDUCTION;
    else if (strcmp(text, "local") == 0) *mode = MODE_LOCAL;
    else if (strcmp(text, "critical") == 0) *mode = MODE_CRITICAL;
    else if (strcmp(text, "race") == 0) *mode = MODE_RACE;
    else return false;
    return true;
}

static bool parse_schedule(const char *text, schedule_t *schedule) {
    if (strcmp(text, "static") == 0) *schedule = SCHED_STATIC;
    else if (strcmp(text, "static1") == 0 || strcmp(text, "static,1") == 0) *schedule = SCHED_STATIC1;
    else if (strcmp(text, "dynamic") == 0) *schedule = SCHED_DYNAMIC;
    else if (strcmp(text, "guided") == 0) *schedule = SCHED_GUIDED;
    else return false;
    return true;
}

static options_t default_options(void) {
    options_t options;
    options.mode = MODE_REDUCTION;
    options.schedule = SCHED_STATIC;
    options.n = 1000000LL;
    options.threads = 1;
    options.chunk = 0;
    options.repeats = 5;
    options.warmup = 1;
    options.a = 0.0;
    options.b = M_PI;
    options.csv = false;
    options.header = false;
    return options;
}

static bool parse_arguments(int argc, char **argv, options_t *options) {
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            print_usage(argv[0]);
            exit(EXIT_SUCCESS);
        } else if (strcmp(arg, "--csv") == 0) {
            options->csv = true;
        } else if (strcmp(arg, "--header") == 0) {
            options->header = true;
        } else if (i + 1 >= argc) {
            fprintf(stderr, "Missing value after %s\n", arg);
            return false;
        } else if (strcmp(arg, "--mode") == 0) {
            if (!parse_mode(argv[++i], &options->mode)) {
                fprintf(stderr, "Invalid mode: %s\n", argv[i]);
                return false;
            }
        } else if (strcmp(arg, "--schedule") == 0) {
            if (!parse_schedule(argv[++i], &options->schedule)) {
                fprintf(stderr, "Invalid schedule: %s\n", argv[i]);
                return false;
            }
        } else if (strcmp(arg, "--n") == 0) {
            if (!parse_long_long(argv[++i], &options->n) || options->n < 1) {
                fprintf(stderr, "--n must be a positive integer.\n");
                return false;
            }
        } else if (strcmp(arg, "--threads") == 0) {
            if (!parse_int(argv[++i], &options->threads) || options->threads < 1) {
                fprintf(stderr, "--threads must be a positive integer.\n");
                return false;
            }
        } else if (strcmp(arg, "--chunk") == 0) {
            if (!parse_int(argv[++i], &options->chunk) || options->chunk < 0) {
                fprintf(stderr, "--chunk must be zero or a positive integer.\n");
                return false;
            }
        } else if (strcmp(arg, "--repeats") == 0) {
            if (!parse_int(argv[++i], &options->repeats) || options->repeats < 1) {
                fprintf(stderr, "--repeats must be a positive integer.\n");
                return false;
            }
        } else if (strcmp(arg, "--warmup") == 0) {
            if (!parse_int(argv[++i], &options->warmup) || options->warmup < 0) {
                fprintf(stderr, "--warmup must be zero or a positive integer.\n");
                return false;
            }
        } else if (strcmp(arg, "--a") == 0) {
            if (!parse_double_value(argv[++i], &options->a)) {
                fprintf(stderr, "Invalid --a value.\n");
                return false;
            }
        } else if (strcmp(arg, "--b") == 0) {
            if (!parse_double_value(argv[++i], &options->b)) {
                fprintf(stderr, "Invalid --b value.\n");
                return false;
            }
        } else {
            fprintf(stderr, "Unknown option: %s\n", arg);
            return false;
        }
    }

    if (options->a == options->b) {
        fprintf(stderr, "The integration interval must have nonzero length.\n");
        return false;
    }
    if (options->mode == MODE_SERIAL) {
        options->threads = 1;
    }
    return true;
}

static inline double integrand(double x) {
    return sin(x);
}

static double exact_integral(double a, double b) {
    return cos(a) - cos(b);
}

static void configure_openmp(const options_t *options) {
    omp_set_dynamic(0);
    omp_set_num_threads(options->threads);

    switch (options->schedule) {
        case SCHED_STATIC:
            omp_set_schedule(omp_sched_static, options->chunk);
            break;
        case SCHED_STATIC1:
            omp_set_schedule(omp_sched_static, 1);
            break;
        case SCHED_DYNAMIC:
            omp_set_schedule(omp_sched_dynamic, options->chunk > 0 ? options->chunk : 1);
            break;
        case SCHED_GUIDED:
            omp_set_schedule(omp_sched_guided, options->chunk > 0 ? options->chunk : 1);
            break;
    }
}

static int detect_actual_threads(const options_t *options) {
    if (options->mode == MODE_SERIAL) return 1;
    int actual = 1;
    #pragma omp parallel
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }
    return actual;
}

static double trapezoid_serial(double a, double b, long long n) {
    const double h = (b - a) / (double) n;
    double sum = 0.5 * (integrand(a) + integrand(b));
    for (long long i = 1; i < n; ++i) {
        sum += integrand(a + (double) i * h);
    }
    return h * sum;
}

static double trapezoid_reduction(double a, double b, long long n) {
    const double h = (b - a) / (double) n;
    double interior_sum = 0.0;

    #pragma omp parallel for reduction(+:interior_sum) schedule(runtime)
    for (long long i = 1; i < n; ++i) {
        interior_sum += integrand(a + (double) i * h);
    }

    return h * (0.5 * (integrand(a) + integrand(b)) + interior_sum);
}

static double trapezoid_local(double a, double b, long long n) {
    const double h = (b - a) / (double) n;
    double global_sum = 0.0;

    #pragma omp parallel
    {
        double local_sum = 0.0;

        #pragma omp for schedule(runtime) nowait
        for (long long i = 1; i < n; ++i) {
            local_sum += integrand(a + (double) i * h);
        }

        /* Only one merge per thread enters the critical section. */
        #pragma omp critical(local_sum_merge)
        global_sum += local_sum;
    }

    return h * (0.5 * (integrand(a) + integrand(b)) + global_sum);
}

static double trapezoid_critical(double a, double b, long long n) {
    const double h = (b - a) / (double) n;
    double global_sum = 0.0;

    #pragma omp parallel for schedule(runtime)
    for (long long i = 1; i < n; ++i) {
        const double value = integrand(a + (double) i * h);
        /* Correct, but serializes every update and is intentionally inefficient. */
        #pragma omp critical(per_iteration_sum)
        global_sum += value;
    }

    return h * (0.5 * (integrand(a) + integrand(b)) + global_sum);
}

static double trapezoid_race(double a, double b, long long n) {
    const double h = (b - a) / (double) n;
    double shared_sum = 0.0;

    #pragma omp parallel for schedule(runtime) shared(shared_sum)
    for (long long i = 1; i < n; ++i) {
        /* Intentionally incorrect: read-modify-write race on shared_sum. */
        shared_sum += integrand(a + (double) i * h);
    }

    return h * (0.5 * (integrand(a) + integrand(b)) + shared_sum);
}

static double execute_once(const options_t *options) {
    switch (options->mode) {
        case MODE_SERIAL:
            return trapezoid_serial(options->a, options->b, options->n);
        case MODE_REDUCTION:
            return trapezoid_reduction(options->a, options->b, options->n);
        case MODE_LOCAL:
            return trapezoid_local(options->a, options->b, options->n);
        case MODE_CRITICAL:
            return trapezoid_critical(options->a, options->b, options->n);
        case MODE_RACE:
            return trapezoid_race(options->a, options->b, options->n);
        default:
            fprintf(stderr, "Internal error: unknown mode.\n");
            exit(EXIT_FAILURE);
    }
}

static benchmark_t benchmark(const options_t *options) {
    configure_openmp(options);

    benchmark_t result;
    result.actual_threads = detect_actual_threads(options);
    result.exact = exact_integral(options->a, options->b);
    result.approximation = NAN;
    result.abs_error = NAN;
    result.min_time = DBL_MAX;
    result.mean_time = 0.0;
    result.stddev_time = 0.0;
    result.max_time = 0.0;

    for (int i = 0; i < options->warmup; ++i) {
        volatile double warmup_result = execute_once(options);
        (void) warmup_result;
    }

    double mean = 0.0;
    double m2 = 0.0;
    for (int repeat = 0; repeat < options->repeats; ++repeat) {
        const double start = omp_get_wtime();
        const double approximation = execute_once(options);
        const double elapsed = omp_get_wtime() - start;

        if (elapsed < result.min_time) {
            result.min_time = elapsed;
            result.approximation = approximation;
        }
        if (elapsed > result.max_time) result.max_time = elapsed;

        const double delta = elapsed - mean;
        mean += delta / (double) (repeat + 1);
        const double delta2 = elapsed - mean;
        m2 += delta * delta2;
    }

    result.mean_time = mean;
    result.stddev_time = options->repeats > 1
        ? sqrt(m2 / (double) (options->repeats - 1))
        : 0.0;
    result.abs_error = fabs(result.approximation - result.exact);
    return result;
}

static void print_csv_header(void) {
    puts("method,schedule,chunk,n,requested_threads,actual_threads,repeats,warmup,a,b,approximation,exact,abs_error,min_time_sec,mean_time_sec,stddev_time_sec,max_time_sec");
}

static void print_csv_row(const options_t *options, const benchmark_t *result) {
    const int effective_chunk = options->schedule == SCHED_STATIC1 ? 1 : options->chunk;
    printf("%s,%s,%d,%lld,%d,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
           mode_name(options->mode),
           options->mode == MODE_SERIAL ? "none" : schedule_name(options->schedule),
           options->mode == MODE_SERIAL ? 0 : effective_chunk,
           options->n,
           options->threads,
           result->actual_threads,
           options->repeats,
           options->warmup,
           options->a,
           options->b,
           result->approximation,
           result->exact,
           result->abs_error,
           result->min_time,
           result->mean_time,
           result->stddev_time,
           result->max_time);
}

static void print_human_readable(const options_t *options, const benchmark_t *result) {
    printf("Trapezoidal integration of sin(x)\n");
    printf("---------------------------------\n");
    printf("Mode                 : %s\n", mode_name(options->mode));
    printf("Schedule             : %s\n", options->mode == MODE_SERIAL ? "none" : schedule_name(options->schedule));
    printf("Chunk size           : %d\n", options->mode == MODE_SERIAL ? 0 : (options->schedule == SCHED_STATIC1 ? 1 : options->chunk));
    printf("Interval             : [%.15g, %.15g]\n", options->a, options->b);
    printf("Trapezoids (n)       : %lld\n", options->n);
    printf("Requested threads    : %d\n", options->threads);
    printf("Actual threads       : %d\n", result->actual_threads);
    printf("Timed repetitions    : %d\n", options->repeats);
    printf("Warm-up repetitions  : %d\n", options->warmup);
    printf("Approximation        : %.17g\n", result->approximation);
    printf("Exact value          : %.17g\n", result->exact);
    printf("Absolute error       : %.17g\n", result->abs_error);
    printf("Minimum time (s)     : %.9f\n", result->min_time);
    printf("Mean time (s)        : %.9f\n", result->mean_time);
    printf("Std. deviation (s)   : %.9f\n", result->stddev_time);
    printf("Maximum time (s)     : %.9f\n", result->max_time);

    if (options->mode == MODE_RACE) {
        printf("\nWARNING: race mode is intentionally incorrect and contains a data race.\n");
    } else if (options->mode == MODE_CRITICAL) {
        printf("\nNOTE: critical mode is correct but intentionally serializes every update.\n");
    }
}

int main(int argc, char **argv) {
    options_t options = default_options();
    if (!parse_arguments(argc, argv, &options)) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    benchmark_t result = benchmark(&options);
    if (options.csv) {
        if (options.header) print_csv_header();
        print_csv_row(&options, &result);
    } else {
        print_human_readable(&options, &result);
    }
    return EXIT_SUCCESS;
}
