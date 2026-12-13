#include "bfl/bfl.hpp"
#include <array>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace bfl;

void check(bool condition) {
    if (!condition) throw std::runtime_error("BFL test failed");
}

int main(int argc, char**) {
    if (argc == 2) {
        const auto circuit = Circuit::paper();
        std::vector<Word> rows(513), labels(513);
        for (unsigned i = 0; i < rows.size(); ++i) {
            rows[i] = (i * 41U + 13U) & 255U;
            labels[i] = (i / 3U) & 1U;
        }
        auto weights = circuit.zeros();
        for (unsigned i = 0; i < weights.size(); ++i)
            weights[i] = static_cast<std::uint8_t>(i * 37U + 17U);
        const auto output = circuit.evaluate(weights, circuit.pack(rows), rows.size());
        for (auto word : output[0]) std::cout << word << ' ';
        std::cout << '\n';
        const Batch batch(circuit, rows, labels);
        const auto errors = batch.errors(weights);
        for (unsigned i = 0; i < circuit.bits(); ++i) {
            auto candidate = weights;
            candidate[i/8] ^= static_cast<std::uint8_t>(1U << (i%8));
            const auto [benefit, cost] = Batch::change(errors, batch.errors(candidate));
            std::cout << benefit << ' ' << cost << '\n';
        }
        return 0;
    }
    const Circuit lut(3, {{0,1,2}}, {3});
    const std::array<Word, 8> truth{0,1,2,3,4,5,6,7};
    for (unsigned table = 0; table < 256; ++table) {
        const Weights weights{static_cast<std::uint8_t>(table)};
        check(lut.evaluate(weights, lut.pack(truth), truth.size(), Backend::scalar)[0][0] == table);
    }
    const auto circuit = Circuit::paper();
    check(circuit.bits() == 112 && circuit.zeros().size() == 14);
    std::mt19937 rng(19);
    for (unsigned size : {1U, 63U, 64U, 65U, 257U, 513U, 1024U}) {
        std::vector<Word> rows(size), labels(size);
        for (auto& row : rows) row = rng() & 255U;
        for (auto& label : labels) label = rng() & 1U;
        auto weights = circuit.zeros();
        for (auto& byte : weights) byte = static_cast<std::uint8_t>(rng());
        const auto packed = circuit.pack(rows);
        const auto expected = circuit.evaluate(weights, packed, size, Backend::scalar);
        for (auto backend : {Backend::automatic, Backend::avx2, Backend::avx512})
            if (available(backend))
                check(circuit.evaluate(weights, packed, size, backend) == expected);
        auto [loaded, loaded_weights] = Circuit::deserialize(circuit.serialize(weights));
        check(loaded == circuit && loaded_weights == weights);
        check(loaded.evaluate(loaded_weights, packed, size) == expected);
        const Batch batch(circuit, rows, labels);
        for (std::size_t i = 0; i < circuit.bits(); ++i) {
            auto proposal = weights;
            proposal[i/8] ^= static_cast<std::uint8_t>(1U << (i%8));
            const auto [benefit, cost] = Batch::change(batch.errors(weights), batch.errors(proposal));
            check(batch.loss(proposal) + benefit == batch.loss(weights) + cost);
            check(batch.state_errors(batch.candidate(batch.state(weights), proposal, {&i, 1}))
                  == batch.errors(proposal));
        }
    }
    const Circuit multi(2, {{0,1}, {0,1}}, {2,3});
    const std::array<Word, 4> x{0,1,2,3}, y{0,1,1,2}, v{0,0,1,3};
    const Batch train(multi, x, y), valid(multi, x, v);
    const auto serial = fit(train, valid, {8,8,12,1,98,false});
    const auto parallel = fit(train, valid, {8,8,12,3,98,true});
    check(serial.weights == parallel.weights && serial.trace == parallel.trace);
    check(train.loss(serial.weights) == serial.training);
    for (std::size_t i = 1; i < serial.trace.size(); ++i)
        if (serial.trace[i].restart == serial.trace[i-1].restart)
            check(serial.trace[i].training <= serial.trace[i-1].training);
    std::cout << "AVX2 " << available(Backend::avx2) << ", AVX-512 "
              << available(Backend::avx512) << '\n';
}
