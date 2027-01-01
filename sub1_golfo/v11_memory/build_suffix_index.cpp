// Constructor paralelo OpenMP (C++17) de Suffix-Trie Inverso exacto (profundidad 20) + Hot-Context Cache (B_c > K)
// 100% determinista, <eos>=1 estricto (nunca cruza documentos ni filas), salida binaria directa para safetensors/PyTorch.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <omp.h>

static constexpr int ROW_LEN = 1001;
static constexpr int VOCAB = 16384;
static constexpr int EOS_ID = 1;
static constexpr int MAX_DEPTH = 20;  // cubre contextos hasta 20 tokens (n-gramas hasta orden 21)

struct HotEntry {
    int32_t lo;
    int32_t total_b;
    int32_t uniq_u;
    int32_t n_stored;
    std::vector<int16_t> toks;
    std::vector<int32_t> cnts;
};

static inline bool cmp_rev_suffix(const int16_t* corpus, int32_t a, int32_t b, int start_d) {
    for (int d = start_d; d < MAX_DEPTH; ++d) {
        int16_t ta = corpus[a - d];
        int16_t tb = corpus[b - d];
        if (ta != tb) return ta < tb;
        if (ta == EOS_ID) return a < b;  // ambos alcanzan <eos> al mismo depth
    }
    return a < b;
}

template <typename T>
static void write_vec(const std::string& path, const std::vector<T>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Error opening " << path << "\n";
        std::exit(1);
    }
    if (!v.empty()) {
        f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: build_suffix_index <shard_tokens.uint16> <n_rows> <out_dir> [hot_thresh=48] [hot_topk=24] [excl_lo=-1] [excl_hi=-1]\n";
        return 1;
    }
    const std::string tok_path = argv[1];
    const int64_t n_rows = std::stoll(argv[2]);
    const std::string out_dir = argv[3];
    const int hot_thresh = (argc >= 5) ? std::stoi(argv[4]) : 48;
    const int hot_topk = (argc >= 6) ? std::stoi(argv[5]) : 24;
    const int64_t excl_lo = (argc >= 7) ? std::stoll(argv[6]) : -1;
    const int64_t excl_hi = (argc >= 8) ? std::stoll(argv[7]) : -1;

    const double t0 = omp_get_wtime();
    const int64_t n_tot = n_rows * ROW_LEN;
    std::vector<int16_t> corpus(n_tot);
    {
        std::ifstream f(tok_path, std::ios::binary);
        if (!f) {
            std::cerr << "Cannot open " << tok_path << "\n";
            return 1;
        }
        // uint16 values in [0, 16383] are bit-identical as non-negative int16_t
        f.read(reinterpret_cast<char*>(corpus.data()), n_tot * sizeof(int16_t));
        if (!f) {
            std::cerr << "Short read on " << tok_path << " (wanted " << n_tot << " tokens)\n";
            return 1;
        }
    }

    // 1. Conteo por bucket de token actual corpus[p] (excluyendo c==0, c==1000 y corpus[p]==EOS_ID)
    std::vector<int64_t> counts(VOCAB, 0);
    #pragma omp parallel
    {
        std::vector<int64_t> local(VOCAB, 0);
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < n_rows; ++r) {
            if (excl_lo >= 0 && r >= excl_lo && r < excl_hi) continue;
            const int64_t base = r * ROW_LEN;
            for (int c = 1; c < ROW_LEN - 1; ++c) {
                int16_t tok = corpus[base + c];
                if (tok != EOS_ID && tok >= 0 && tok < VOCAB) {
                    local[tok]++;
                }
            }
        }
        #pragma omp critical
        {
            for (int v = 0; v < VOCAB; ++v) counts[v] += local[v];
        }
    }

    std::vector<int32_t> bucket1(VOCAB + 1, 0);
    int64_t total_pos = 0;
    for (int v = 0; v < VOCAB; ++v) {
        bucket1[v] = static_cast<int32_t>(total_pos);
        total_pos += counts[v];
    }
    bucket1[VOCAB] = static_cast<int32_t>(total_pos);

    std::vector<int32_t> sa(total_pos);
    {
        std::vector<int32_t> cursor = bucket1;
        for (int64_t r = 0; r < n_rows; ++r) {
            if (excl_lo >= 0 && r >= excl_lo && r < excl_hi) continue;
            const int64_t base = r * ROW_LEN;
            for (int c = 1; c < ROW_LEN - 1; ++c) {
                int16_t tok = corpus[base + c];
                if (tok != EOS_ID && tok >= 0 && tok < VOCAB) {
                    sa[cursor[tok]++] = static_cast<int32_t>(base + c);
                }
            }
        }
    }
    const double t1 = omp_get_wtime();
    std::printf("[1/3] Bucketed %lld positions from %lld rows (excl=[%lld,%lld)) in %.2fs\n",
                (long long)total_pos, (long long)n_rows, (long long)excl_lo, (long long)excl_hi, t1 - t0);
    std::fflush(stdout);

    // 2. Ordenación paralela en 2 niveles: radix por corpus[p-1] para buckets grandes + std::sort por profundidad 2..19
    // Dividimos los buckets > 4096 por corpus[p-1] para balancear los 16 hilos OpenMP al 100%!
    struct RangeTask {
        int32_t lo;
        int32_t hi;
        int start_d;
    };
    std::vector<RangeTask> tasks;
    tasks.reserve(500000);
    std::vector<int> big_buckets;
    for (int v = 0; v < VOCAB; ++v) {
        int32_t lo = bucket1[v];
        int32_t hi = bucket1[v + 1];
        int32_t sz = hi - lo;
        if (sz <= 1) continue;
        if (sz <= 4096) {
            tasks.push_back({lo, hi, 1});
        } else {
            big_buckets.push_back(v);
        }
    }

    // Radix split por corpus[p-1] en paralelo sobre los big_buckets
    std::vector<std::vector<RangeTask>> big_subtasks(big_buckets.size());
    #pragma omp parallel for schedule(dynamic, 1)
    for (int bi = 0; bi < (int)big_buckets.size(); ++bi) {
        int v = big_buckets[bi];
        int32_t lo = bucket1[v];
        int32_t hi = bucket1[v + 1];
        int32_t sz = hi - lo;

        std::vector<int32_t> cnt1(VOCAB, 0);
        for (int32_t i = lo; i < hi; ++i) {
            cnt1[corpus[sa[i] - 1]]++;
        }
        std::vector<int32_t> off1(VOCAB + 1, 0);
        int32_t acc = 0;
        for (int u = 0; u < VOCAB; ++u) {
            off1[u] = acc;
            acc += cnt1[u];
        }
        off1[VOCAB] = acc;

        std::vector<int32_t> tmp(sz);
        std::vector<int32_t> cur1 = off1;
        for (int32_t i = lo; i < hi; ++i) {
            int32_t p = sa[i];
            tmp[cur1[corpus[p - 1]]++] = p;
        }
        std::memcpy(sa.data() + lo, tmp.data(), static_cast<size_t>(sz) * sizeof(int32_t));

        auto& out_t = big_subtasks[bi];
        for (int u = 0; u < VOCAB; ++u) {
            int32_t slo = lo + off1[u];
            int32_t shi = lo + off1[u + 1];
            if (shi - slo > 1) {
                if (u == EOS_ID) {
                    // Ya alcanzan <eos> en d=1: solo ordenar por posicion ascendente
                    std::sort(sa.begin() + slo, sa.begin() + shi);
                } else {
                    out_t.push_back({slo, shi, 2});
                }
            }
        }
    }
    for (auto& vec : big_subtasks) {
        tasks.insert(tasks.end(), vec.begin(), vec.end());
    }
    big_subtasks.clear();

    // Ordenar tareas de mayor a menor tamaño para dynamic scheduling sin colas largas
    std::sort(tasks.begin(), tasks.end(), [](const RangeTask& a, const RangeTask& b) {
        return (a.hi - a.lo) > (b.hi - b.lo);
    });

    const int16_t* corp_ptr = corpus.data();
    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t ti = 0; ti < (int64_t)tasks.size(); ++ti) {
        const auto& tk = tasks[ti];
        const int sd = tk.start_d;
        std::sort(sa.begin() + tk.lo, sa.begin() + tk.hi, [corp_ptr, sd](int32_t a, int32_t b) {
            return cmp_rev_suffix(corp_ptr, a, b, sd);
        });
    }

    const double t2 = omp_get_wtime();
    std::printf("[2/3] Sorted %lld reversed suffixes (%zu sub-buckets) in %.2fs\n",
                (long long)total_pos, tasks.size(), t2 - t1);
    std::fflush(stdout);

    // 3. Construir Hot-Context Cache indexado por `lo` para órdenes k_ctx = 2..6 (n = 3..7-gramas) donde B_c > hot_thresh
    // Nota: para cada orden k_ctx, procesamos los 16384 buckets de token 0 en paralelo y concatenamos en orden ascendente de `lo`!
    for (int k_ctx = 2; k_ctx <= 6; ++k_ctx) {
        const int order_n = k_ctx + 1;
        std::vector<std::vector<HotEntry>> per_v(VOCAB);

        #pragma omp parallel for schedule(dynamic, 4)
        for (int v = 0; v < VOCAB; ++v) {
            int32_t b_lo = bucket1[v];
            int32_t b_hi = bucket1[v + 1];
            if (b_hi - b_lo <= hot_thresh) continue;

            std::vector<HotEntry> loc;
            std::unordered_map<int16_t, int32_t> cmap;
            cmap.reserve(256);

            int32_t i = b_lo;
            while (i < b_hi) {
                int32_t p0 = sa[i];
                // Comprobar si el contexto de longitud k_ctx cruza <eos>
                bool valid = true;
                for (int d = 1; d < k_ctx; ++d) {
                    if (corp_ptr[p0 - d] == EOS_ID) {
                        valid = false;
                        break;
                    }
                }
                int32_t j = i + 1;
                while (j < b_hi) {
                    int32_t pj = sa[j];
                    bool eq = true;
                    for (int d = 1; d < k_ctx; ++d) {
                        if (corp_ptr[pj - d] != corp_ptr[p0 - d]) {
                            eq = false;
                            break;
                        }
                    }
                    if (!eq) break;
                    ++j;
                }
                int32_t run_len = j - i;
                if (valid && run_len > hot_thresh) {
                    cmap.clear();
                    for (int32_t r = i; r < j; ++r) {
                        cmap[corp_ptr[sa[r] + 1]]++;
                    }
                    std::vector<std::pair<int32_t, int16_t>> pairs;
                    pairs.reserve(cmap.size());
                    for (const auto& kv : cmap) {
                        pairs.push_back({kv.second, kv.first});
                    }
                    int keep = std::min<int>(hot_topk, (int)pairs.size());
                    std::partial_sort(
                        pairs.begin(), pairs.begin() + keep, pairs.end(),
                        [](const auto& a, const auto& b) {
                            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                        }
                    );
                    HotEntry he;
                    he.lo = i;
                    he.total_b = run_len;
                    he.uniq_u = static_cast<int32_t>(pairs.size());
                    he.n_stored = keep;
                    he.toks.resize(keep);
                    he.cnts.resize(keep);
                    for (int m = 0; m < keep; ++m) {
                        he.cnts[m] = pairs[m].first;
                        he.toks[m] = pairs[m].second;
                    }
                    loc.push_back(std::move(he));
                }
                i = j;
            }
            per_v[v] = std::move(loc);
        }

        // Aplanar en orden estrictamente creciente de `lo`
        std::vector<int32_t> hot_lo, hot_b, hot_u, hot_off, hot_cnt;
        std::vector<int16_t> hot_tok;
        int64_t n_ent = 0, n_items = 0;
        for (int v = 0; v < VOCAB; ++v) {
            n_ent += per_v[v].size();
            for (const auto& e : per_v[v]) n_items += e.n_stored;
        }
        hot_lo.reserve(n_ent);
        hot_b.reserve(n_ent);
        hot_u.reserve(n_ent);
        hot_off.reserve(n_ent + 1);
        hot_tok.reserve(n_items);
        hot_cnt.reserve(n_items);

        int32_t cur_off = 0;
        for (int v = 0; v < VOCAB; ++v) {
            for (const auto& e : per_v[v]) {
                hot_lo.push_back(e.lo);
                hot_b.push_back(e.total_b);
                hot_u.push_back(e.uniq_u);
                hot_off.push_back(cur_off);
                for (int m = 0; m < e.n_stored; ++m) {
                    hot_tok.push_back(e.toks[m]);
                    hot_cnt.push_back(e.cnts[m]);
                }
                cur_off += e.n_stored;
            }
        }
        hot_off.push_back(cur_off);

        std::string pfx = out_dir + "/hot_n" + std::to_string(order_n);
        write_vec(pfx + "_lo.i32", hot_lo);
        write_vec(pfx + "_b.i32", hot_b);
        write_vec(pfx + "_u.i32", hot_u);
        write_vec(pfx + "_off.i32", hot_off);
        write_vec(pfx + "_tok.i16", hot_tok);
        write_vec(pfx + "_cnt.i32", hot_cnt);

        double mb = (hot_lo.size() * 16.0 + hot_tok.size() * 6.0) / 1e6;
        std::printf("  [hot n=%d] entries=%lld items=%lld (%.1f MB)\n",
                    order_n, (long long)n_ent, (long long)n_items, mb);
        std::fflush(stdout);
    }

    write_vec(out_dir + "/sa_corpus.i16", corpus);
    write_vec(out_dir + "/sa_idx.i32", sa);
    write_vec(out_dir + "/sa_bucket1.i32", bucket1);

    const double t3 = omp_get_wtime();
    std::printf("[3/3] Saved index to %s in %.2fs (total=%.2fs)\n",
                out_dir.c_str(), t3 - t2, t3 - t0);
    return 0;
}
