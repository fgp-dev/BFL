#include "bfl/bfl.hpp"

#include <chrono>
#include <iostream>
#include <numeric>
#include <string_view>

using namespace bfl;
using Clock = std::chrono::steady_clock;

Circuit layered(unsigned depth, unsigned width) {
    std::vector<std::vector<unsigned>> wiring;
    for (unsigned layer = 0; layer < depth; ++layer) {
        const unsigned count = layer ? width : 8;
        const unsigned start = layer ? 8 + (layer - 1) * width : 0;
        for (unsigned i = 0; i < width; ++i)
            wiring.push_back({start + i % count, start + (i+1) % count, start + (i+2) % count});
    }
    return {8, std::move(wiring), {8 + (depth - 1) * width}};
}

int main() {
    std::cout << "depth,width,backend,incremental,seed,bits,bytes,train_seconds,"
                 "train_accuracy,validation_accuracy,test_accuracy,gap,evaluations,accepted,rejected,"
                 "pair_accepted,pair_rejected,latency_ns,batch_ns,rows_per_second,checksum\n";
    for (const unsigned depth : {1U, 2U, 3U})
        for (const unsigned width : {4U, 8U}) {
            const auto circuit = layered(depth, width);
            std::vector<Word> rows(256), labels(256), inference(2048);
            std::iota(rows.begin(), rows.end(), Word{0});
            for (std::size_t i = 0; i < labels.size(); ++i)
                labels[i] = ((i >> 2) ^ (i >> 1) ^ i) & 1;
            for (std::size_t i = 0; i < inference.size(); ++i) inference[i] = i & 255U;
            const auto packed = circuit.pack(inference);
            const auto single = circuit.pack(std::span(rows).first(1));
            const auto xs = std::span(rows), ys = std::span(labels);
            for (const auto backend : {Backend::scalar, Backend::avx2, Backend::avx512}) {
                if (!available(backend)) continue;
                const std::string_view name = backend == Backend::scalar ? "scalar" :
                    (backend == Backend::avx2 ? "avx2" : "avx512");
                const Batch train(circuit, xs.first(128), ys.first(128), backend);
                const Batch valid(circuit, xs.subspan(128,64), ys.subspan(128,64), backend);
                const Batch test(circuit, xs.last(64), ys.last(64), backend);
                for (bool incremental : {false, true}) {
                    for (Word seed = 0; seed < 10; ++seed) {
                        auto start = Clock::now();
                        const auto result = fit(train, valid, {4,6,16,2,seed,incremental});
                        const double training = std::chrono::duration<double>(Clock::now() - start).count();
                        Word checksum = 0;
                        constexpr double repetitions = 100;
                        start = Clock::now();
                        for (int i = 0; i < repetitions; ++i)
                            checksum += circuit.evaluate(result.weights, single, 1, backend)[0][0];
                        const double latency = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / repetitions;
                        start = Clock::now();
                        for (int i = 0; i < repetitions; ++i)
                            checksum += circuit.evaluate(result.weights, packed, inference.size(), backend)[0][0];
                        const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
                        const double train_accuracy = 1.0 - static_cast<double>(result.training)/128;
                        const double test_accuracy = 1.0 - static_cast<double>(test.loss(result.weights))/64;
                        std::cout << depth << ',' << width << ',' << name << ',' << incremental << ','
                                  << seed << ',' << circuit.bits() << ',' << result.weights.size() << ','
                                  << training << ',' << train_accuracy << ','
                                  << 1.0 - static_cast<double>(result.validation)/64 << ',' << test_accuracy << ','
                                  << train_accuracy - test_accuracy << ',' << result.evaluations << ','
                                  << result.accepted << ',' << result.rejected << ',' << result.pair_accepted << ','
                                  << result.pair_rejected << ',' << latency << ',' << elapsed * 1e9 / repetitions << ','
                                  << repetitions * static_cast<double>(inference.size()) / elapsed << ',' << checksum << '\n';
                    }
                }
            }
        }
}
