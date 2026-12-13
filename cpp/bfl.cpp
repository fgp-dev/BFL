#include "bfl/bfl.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <exception>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <immintrin.h>
#define BFL_X86_TARGETS 1
#else
#define BFL_X86_TARGETS 0
#endif

namespace bfl {
namespace {
using Mux = void (*)(Word*, const Word*, const Word*, std::size_t);

void scalar_mux(Word* a, const Word* b, const Word* q, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i)
        a[i] ^= (a[i] ^ b[i]) & q[i];
}

#if BFL_X86_TARGETS
__attribute__((target("avx2")))
void avx2_mux(Word* a, const Word* b, const Word* q, std::size_t count) {
    std::size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const auto y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const auto z = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + i),
            _mm256_xor_si256(x, _mm256_and_si256(_mm256_xor_si256(x, y), z)));
    }
    scalar_mux(a + i, b + i, q + i, count - i);
}

__attribute__((target("avx512f")))
void avx512_mux(Word* a, const Word* b, const Word* q, std::size_t count) {
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const auto x = _mm512_loadu_si512(a + i);
        const auto y = _mm512_loadu_si512(b + i);
        const auto z = _mm512_loadu_si512(q + i);
        _mm512_storeu_si512(a + i, _mm512_ternarylogic_epi64(x, y, z, 0xd8));
    }
    scalar_mux(a + i, b + i, q + i, count - i);
}

__attribute__((target("popcnt")))
unsigned hardware_count(Word value) { return static_cast<unsigned>(_mm_popcnt_u64(value)); }
#endif

Mux dispatch(Backend backend) {
    if (!available(backend))
        throw std::invalid_argument("requested backend unavailable");
#if BFL_X86_TARGETS
    if (backend == Backend::avx512 || (backend == Backend::automatic && available(Backend::avx512)))
        return avx512_mux;
    if (backend == Backend::avx2 || (backend == Backend::automatic && available(Backend::avx2)))
        return avx2_mux;
#endif
    return scalar_mux;
}

unsigned portable_count(Word value) { return static_cast<unsigned>(std::popcount(value)); }

auto counter() {
#if BFL_X86_TARGETS
    if (__builtin_cpu_supports("popcnt"))
        return hardware_count;
#endif
    return portable_count;
}

std::size_t words(std::size_t rows) { return rows / 64 + (rows % 64 != 0); }
Word tail(std::size_t rows) { return rows % 64 ? (Word{1} << (rows % 64)) - 1 : ~Word{0}; }
void flip(Weights& weights, std::size_t i) {
    weights[i / 8] ^= static_cast<std::uint8_t>(1U << (i % 8));
}
void xor_planes(Planes& lhs, const Planes& rhs) {
    for (std::size_t i = 0; i < lhs.size(); ++i)
        for (std::size_t j = 0; j < lhs[i].size(); ++j)
            lhs[i][j] ^= rhs[i][j];
}
std::uint64_t popcount(const Planes& planes) {
    const auto count = counter();
    std::uint64_t total = 0;
    for (const auto& plane : planes)
        for (Word word : plane)
            total += count(word);
    return total;
}
}

bool available(Backend backend) {
#if BFL_X86_TARGETS
    if (backend == Backend::avx2) return __builtin_cpu_supports("avx2");
    if (backend == Backend::avx512) return __builtin_cpu_supports("avx512f");
#endif
    return backend == Backend::scalar || backend == Backend::automatic;
}

Circuit::Circuit(unsigned inputs, std::vector<std::vector<unsigned>> wiring,
                 std::vector<unsigned> outputs)
    : inputs_(inputs), wiring_(std::move(wiring)), outputs_(std::move(outputs)), offsets_{0} {
    if (!inputs_ || inputs_ > 64 || outputs_.empty() || outputs_.size() > 64)
        throw std::invalid_argument("expected 1 to 64 inputs and outputs");
    for (std::size_t i = 0; i < wiring_.size(); ++i) {
        const auto& parents = wiring_[i];
        if (parents.size() > 20 || std::any_of(parents.begin(), parents.end(),
                [&](unsigned p) { return p >= inputs_ + i; }))
            throw std::invalid_argument("invalid LUT arity or wiring");
        offsets_.push_back(offsets_.back() + (std::size_t{1} << parents.size()));
    }
    for (unsigned output : outputs_)
        if (output >= inputs_ + wiring_.size())
            throw std::invalid_argument("invalid output");
}

Circuit Circuit::paper() {
    return {8, {{0,1,2},{2,3,4},{4,5,6},{6,7,0},{0,3,6},{1,4,7},{0,2,5},
                {1,3,7},{8,9,12},{10,11,13},{8,10,14},{9,11,15},{16,17,18,19}}, {20}};
}

void Circuit::validate(const Weights& weights) const {
    if (weights.size() != (bits() + 7) / 8 || (bits() % 8 && weights.back() >> (bits() % 8)))
        throw std::invalid_argument("invalid packed weights");
}

Planes Circuit::pack(std::span<const Word> rows) const {
    Planes packed(inputs_, std::vector<Word>(words(rows.size())));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (inputs_ < 64 && rows[i] >> inputs_)
            throw std::invalid_argument("input out of range");
        for (unsigned j = 0; j < inputs_; ++j)
            packed[j][i / 64] |= ((rows[i] >> j) & 1) << (i % 64);
    }
    return packed;
}

void Circuit::node(Planes& signals, const Weights& weights, std::size_t index, Mux mux) const {
    const auto& parents = wiring_[index];
    const auto width = signals[0].size();
    if (!width) return;
    const std::size_t leaves = offsets_[index + 1] - offsets_[index];
    std::vector<Word> scratch(leaves * width);
    for (std::size_t leaf = 0; leaf < leaves; ++leaf) {
        const auto bit = offsets_[index] + leaf;
        const Word value = (weights[bit / 8] >> (bit % 8)) & 1U;
        std::fill_n(scratch.data() + leaf * width, width, Word{0} - value);
    }
    std::size_t stride = 1;
    for (auto parent : parents) {
        for (std::size_t leaf = 0; leaf < leaves; leaf += 2 * stride)
            mux(scratch.data() + leaf * width, scratch.data() + (leaf + stride) * width,
                signals[parent].data(), width);
        stride *= 2;
    }
    signals[inputs_ + index].assign(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(width));
}

Planes Circuit::forward(const Weights& weights, const Planes& input, Backend backend) const {
    validate(weights);
    const Mux mux = dispatch(backend);
    Planes signals = input;
    signals.resize(inputs_ + wiring_.size());
    for (std::size_t i = 0; i < wiring_.size(); ++i)
        node(signals, weights, i, mux);
    return signals;
}

Planes Circuit::select(const Planes& signals, std::size_t rows) const {
    Planes result;
    for (unsigned output : outputs_) {
        result.push_back(signals[output]);
        if (rows) result.back().back() &= tail(rows);
    }
    return result;
}

Planes Circuit::evaluate(const Weights& weights, const Planes& input, std::size_t rows,
                         Backend backend) const {
    if (input.size() != inputs_ || std::any_of(input.begin(), input.end(),
            [&](const auto& p) { return p.size() != words(rows); }))
        throw std::invalid_argument("invalid packed input dimensions");
    return select(forward(weights, input, backend), rows);
}

std::string Circuit::serialize(const Weights& weights) const {
    validate(weights);
    std::ostringstream out;
    out << "BFL1 " << inputs_ << ' ' << wiring_.size() << ' ' << outputs_.size() << '\n';
    for (const auto& parents : wiring_) {
        out << parents.size();
        for (auto parent : parents) out << ' ' << parent;
        out << '\n';
    }
    for (auto output : outputs_) out << output << ' ';
    out << '\n' << std::hex << std::setfill('0');
    for (auto byte : weights) out << std::setw(2) << static_cast<unsigned>(byte);
    return out.str();
}

std::pair<Circuit, Weights> Circuit::deserialize(const std::string& text) {
    std::istringstream in(text);
    std::string magic;
    unsigned inputs, nodes, outputs;
    if (!(in >> magic >> inputs >> nodes >> outputs) || magic != "BFL1" ||
        nodes > text.size() || outputs > 64)
        throw std::invalid_argument("invalid model header");
    std::vector<std::vector<unsigned>> wiring(nodes);
    for (auto& parents : wiring) {
        unsigned arity;
        if (!(in >> arity) || arity > 20) throw std::invalid_argument("invalid arity");
        parents.resize(arity);
        for (auto& parent : parents)
            if (!(in >> parent)) throw std::invalid_argument("missing parent");
    }
    std::vector<unsigned> ports(outputs);
    for (auto& port : ports)
        if (!(in >> port)) throw std::invalid_argument("missing output");
    Circuit circuit(inputs, std::move(wiring), std::move(ports));
    Weights weights = circuit.zeros();
    std::string hex, extra;
    in >> hex;
    if (hex.size() != 2 * weights.size() || in >> extra ||
        hex.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
        throw std::invalid_argument("invalid parameter encoding");
    for (std::size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<std::uint8_t>(std::stoul(hex.substr(2*i, 2), nullptr, 16));
    circuit.validate(weights);
    return {std::move(circuit), std::move(weights)};
}

Batch::Batch(Circuit circuit, std::span<const Word> rows, std::span<const Word> targets, Backend backend)
    : circuit_(std::move(circuit)), inputs_(circuit_.pack(rows)), rows_(rows.size()), backend_(backend) {
    if (rows.empty() || rows.size() != targets.size())
        throw std::invalid_argument("expected equally sized nonempty inputs and targets");
    targets_ = Circuit(circuit_.outputs(), {}, {0}).pack(targets);
    dispatch(backend_);
}

Planes Batch::state(const Weights& weights) const { return circuit_.forward(weights, inputs_, backend_); }

Planes Batch::state_errors(const Planes& signals) const {
    auto result = circuit_.select(signals, rows_);
    xor_planes(result, targets_);
    return result;
}

Planes Batch::errors(const Weights& weights) const { return state_errors(state(weights)); }

Planes Batch::derivative(const Weights& weights, std::size_t coordinate) const {
    if (coordinate >= circuit_.bits()) throw std::invalid_argument("invalid coordinate");
    circuit_.validate(weights);
    auto inverted = weights;
    flip(inverted, coordinate);
    auto result = errors(weights);
    xor_planes(result, errors(inverted));
    return result;
}

std::uint64_t Batch::loss(const Weights& weights) const { return popcount(errors(weights)); }

Change Batch::change(const Planes& errors, const Planes& proposal) {
    if (errors.size() != proposal.size()) throw std::invalid_argument("invalid plane count");
    const auto count = counter();
    Change result;
    for (std::size_t i = 0; i < errors.size(); ++i) {
        if (errors[i].size() != proposal[i].size()) throw std::invalid_argument("invalid plane width");
        for (std::size_t j = 0; j < errors[i].size(); ++j) {
            const Word e = errors[i][j];
            const Word d = e ^ proposal[i][j];
            result.benefit += count(e & d);
            result.cost += count(~e & d);
        }
    }
    return result;
}

Planes Batch::candidate(const Planes& current, const Weights& weights,
                        std::span<const std::size_t> coordinates) const {
    const auto& wiring = circuit_.wiring_;
    const auto& offsets = circuit_.offsets_;
    const auto inputs = circuit_.inputs_;
    circuit_.validate(weights);
    if (current.size() != inputs + wiring.size() ||
        std::any_of(current.begin(), current.end(),
                    [&](const auto& plane) { return plane.size() != words(rows_); }))
        throw std::invalid_argument("invalid cached state");
    Planes signals = current;
    std::vector<bool> dirty(signals.size());
    for (auto coordinate : coordinates) {
        if (coordinate >= circuit_.bits()) throw std::invalid_argument("invalid coordinate");
        const auto owner = std::upper_bound(offsets.begin(), offsets.end(), coordinate) - offsets.begin() - 1;
        dirty[inputs + static_cast<std::size_t>(owner)] = true;
    }
    const Mux mux = dispatch(backend_);
    for (std::size_t i = 0; i < wiring.size(); ++i) {
        if (dirty[inputs + i] || std::any_of(wiring[i].begin(), wiring[i].end(),
                [&](unsigned p) { return dirty[p]; })) {
            circuit_.node(signals, weights, i, mux);
            dirty[inputs + i] = signals[inputs + i] != current[inputs + i];
        }
    }
    return signals;
}

namespace {
Result restart(const Batch& train, const Batch& valid, const Options& options, unsigned index) {
    auto weights = train.circuit().zeros();
    const auto bits = train.circuit().bits();
    std::seed_seq seed{static_cast<unsigned>(options.seed),
                       static_cast<unsigned>(options.seed >> 32), index};
    std::mt19937_64 rng(seed);
    for (auto& byte : weights) byte = static_cast<std::uint8_t>(rng());
    if (bits % 8) weights.back() &= static_cast<std::uint8_t>((1U << (bits % 8)) - 1);
    std::vector<std::size_t> order(bits);
    auto state = options.incremental ? train.state(weights) : Planes{};
    auto errors = options.incremental ? train.state_errors(state) : train.errors(weights);
    auto loss = popcount(errors);
    Result result;
    result.evaluations = 1;
    const auto propose = [&](std::span<const std::size_t> coordinates) {
        auto proposal = weights;
        for (auto coordinate : coordinates) flip(proposal, coordinate);
        auto proposed_state = options.incremental ? train.candidate(state, proposal, coordinates) : Planes{};
        auto proposed_errors = options.incremental ? train.state_errors(proposed_state) : train.errors(proposal);
        ++result.evaluations;
        const auto [benefit, cost] = Batch::change(errors, proposed_errors);
        if (benefit <= cost) return false;
        loss -= benefit - cost;
        weights = std::move(proposal);
        errors = std::move(proposed_errors);
        state = std::move(proposed_state);
        return true;
    };
    for (unsigned sweep = 0; sweep < options.sweeps; ++sweep) {
        bool moved = false;
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::shuffle(order.begin(), order.end(), rng);
        for (const auto coordinate : order) {
            if (propose({&coordinate, 1})) {
                ++result.accepted;
                moved = true;
            } else ++result.rejected;
        }
        if (!moved && bits >= 2) {
            std::uniform_int_distribution<std::size_t> first(0, bits - 1), second(0, bits - 2);
            for (unsigned i = 0; i < options.pairs; ++i) {
                const auto a = first(rng);
                const auto b = second(rng);
                const std::size_t pair[] = {a, b + (b >= a)};
                if (propose(pair)) {
                    ++result.pair_accepted;
                    moved = true;
                    break;
                }
                ++result.pair_rejected;
            }
        }
        const auto validation = valid.loss(weights);
        ++result.evaluations;
        result.trace.push_back({index, sweep, loss, validation});
        if (sweep == 0 || std::pair(validation, loss) < std::pair(result.validation, result.training)) {
            result.weights = weights;
            result.training = loss;
            result.validation = validation;
        }
        if (!loss || !moved) break;
    }
    return result;
}
}

Result fit(const Batch& train, const Batch& valid, const Options& options) {
    if (train.circuit() != valid.circuit() || !options.restarts || !options.threads || !options.sweeps)
        throw std::invalid_argument("invalid training configuration");
    std::vector<Result> runs(options.restarts);
    std::vector<std::exception_ptr> failures(options.restarts);
    std::atomic<unsigned> next{0};
    {
        std::vector<std::jthread> workers;
        for (unsigned i = 0; i < std::min(options.threads, options.restarts); ++i)
            workers.emplace_back([&] {
                for (unsigned index = next++; index < options.restarts; index = next++) {
                    try { runs[index] = restart(train, valid, options, index); }
                    catch (...) { failures[index] = std::current_exception(); }
                }
            });
    }
    Result result;
    for (unsigned i = 0; i < options.restarts; ++i) {
        if (failures[i]) std::rethrow_exception(failures[i]);
        auto& run = runs[i];
        if (i == 0 || std::pair(run.validation, run.training) < std::pair(result.validation, result.training)) {
            result.weights = std::move(run.weights);
            result.training = run.training;
            result.validation = run.validation;
        }
        result.evaluations += run.evaluations;
        result.accepted += run.accepted;
        result.rejected += run.rejected;
        result.pair_accepted += run.pair_accepted;
        result.pair_rejected += run.pair_rejected;
        result.trace.insert(result.trace.end(), run.trace.begin(), run.trace.end());
    }
    return result;
}
}
