#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace bfl {
using Word = std::uint64_t;
using Weights = std::vector<std::uint8_t>;
using Planes = std::vector<std::vector<Word>>;
enum class Backend { scalar, automatic, avx2, avx512 };
bool available(Backend backend);

class Circuit {
public:
    Circuit(unsigned inputs, std::vector<std::vector<unsigned>> wiring,
            std::vector<unsigned> outputs);
    static Circuit paper();
    unsigned inputs() const { return inputs_; }
    unsigned outputs() const { return static_cast<unsigned>(outputs_.size()); }
    std::size_t bits() const { return offsets_.back(); }
    Weights zeros() const { return Weights((bits() + 7) / 8); }

    Planes pack(std::span<const Word> rows) const;
    Planes evaluate(const Weights& weights, const Planes& inputs, std::size_t rows,
                    Backend backend = Backend::automatic) const;
    std::string serialize(const Weights& weights) const;
    static std::pair<Circuit, Weights> deserialize(const std::string& text);
    bool operator==(const Circuit&) const = default;

private:
    friend class Batch;
    void validate(const Weights& weights) const;
    void node(Planes& signals, const Weights& weights, std::size_t index,
              void (*mux)(Word*, const Word*, const Word*, std::size_t)) const;
    Planes forward(const Weights&, const Planes&, Backend) const;
    Planes select(const Planes&, std::size_t rows) const;

    unsigned inputs_;
    std::vector<std::vector<unsigned>> wiring_;
    std::vector<unsigned> outputs_;
    std::vector<std::size_t> offsets_;
};

struct Change {
    std::uint64_t benefit{}, cost{};
};

class Batch {
public:
    Batch(Circuit circuit, std::span<const Word> rows, std::span<const Word> targets,
          Backend backend = Backend::automatic);
    Planes errors(const Weights& weights) const;
    Planes derivative(const Weights& weights, std::size_t coordinate) const;
    std::uint64_t loss(const Weights& weights) const;
    static Change change(const Planes& errors, const Planes& proposal);
    const Circuit& circuit() const { return circuit_; }

    // Experimental workspace. A candidate retains cached signals for unaffected nodes.
    Planes state(const Weights& weights) const;
    Planes candidate(const Planes& current, const Weights& weights,
                     std::span<const std::size_t> coordinates) const;
    Planes state_errors(const Planes& signals) const;

private:
    Circuit circuit_;
    Planes inputs_, targets_;
    std::size_t rows_;
    Backend backend_;
};

struct Options {
    unsigned restarts = 80, sweeps = 18, pairs = 120, threads = 1;
    Word seed = 123;
    bool incremental = false;
};
struct Sweep {
    unsigned restart, sweep;
    std::uint64_t training, validation;
    bool operator==(const Sweep&) const = default;
};
struct Result {
    Weights weights;
    std::uint64_t training{}, validation{}, evaluations{};
    std::uint64_t accepted{}, rejected{}, pair_accepted{}, pair_rejected{};
    std::vector<Sweep> trace;
};
Result fit(const Batch& train, const Batch& valid, const Options& options = {});
}
