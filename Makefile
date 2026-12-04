# C++17. The only dependency is the standard library.
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
BUILD := build

LEGACY_TESTS := \
	test_evidence \
	test_parity_oracle \
	test_borderline_cases \
	test_table_lock \
	test_zero_necessity \
	test_prod_facade \
	test_relational_facade

NEW_TESTS := test_legacy_repro test_invariance test_sigma_negation test_orthogonal_frame test_grid_invariance test_g5_g6 test_negative_scales test_construction_invariance

.PHONY: all test clean legacy new $(LEGACY_TESTS) $(NEW_TESTS)

all: test

test: $(LEGACY_TESTS) $(NEW_TESTS)

$(BUILD):
	mkdir -p $(BUILD)

test_evidence: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilegacy/tests legacy/tests/test_evidence.cpp -o $(BUILD)/test_evidence
	./$(BUILD)/test_evidence

test_parity_oracle: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilegacy/tests legacy/tests/test_parity_oracle.cpp -o $(BUILD)/test_parity_oracle
	./$(BUILD)/test_parity_oracle

test_borderline_cases: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilegacy/tests legacy/tests/test_borderline_cases.cpp -o $(BUILD)/test_borderline_cases
	./$(BUILD)/test_borderline_cases

test_table_lock: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilegacy/tests legacy/tests/test_table_lock.cpp -o $(BUILD)/test_table_lock
	./$(BUILD)/test_table_lock

test_zero_necessity: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilegacy/tests legacy/tests/test_zero_necessity.cpp -o $(BUILD)/test_zero_necessity
	./$(BUILD)/test_zero_necessity

test_prod_facade: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilegacy legacy/tests/test_prod_facade.cpp -o $(BUILD)/test_prod_facade
	./$(BUILD)/test_prod_facade

test_relational_facade: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilegacy -Ilegacy/tests legacy/tests/test_relational_facade.cpp -o $(BUILD)/test_relational_facade
	./$(BUILD)/test_relational_facade

test_legacy_repro: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Iinclude -Ilegacy -Ilegacy/tests tests/test_legacy_repro.cpp -o $(BUILD)/test_legacy_repro
	./$(BUILD)/test_legacy_repro

test_invariance: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Iinclude -Ilegacy -Ilegacy/tests tests/test_invariance.cpp -o $(BUILD)/test_invariance
	./$(BUILD)/test_invariance

test_sigma_negation: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilegacy -Ilegacy/tests tests/test_sigma_negation.cpp -o $(BUILD)/test_sigma_negation
	./$(BUILD)/test_sigma_negation

test_orthogonal_frame: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Iinclude -Ilegacy tests/test_orthogonal_frame.cpp -o $(BUILD)/test_orthogonal_frame
	./$(BUILD)/test_orthogonal_frame

test_grid_invariance: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Iinclude -Ilegacy tests/test_grid_invariance.cpp -o $(BUILD)/test_grid_invariance
	./$(BUILD)/test_grid_invariance

test_g5_g6: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Iinclude -Ilegacy tests/test_g5_g6.cpp -o $(BUILD)/test_g5_g6
	./$(BUILD)/test_g5_g6

test_negative_scales: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Iinclude -Ilegacy tests/test_negative_scales.cpp -o $(BUILD)/test_negative_scales
	./$(BUILD)/test_negative_scales

test_construction_invariance: | $(BUILD)
	$(CXX) $(CXXFLAGS) -Iinclude -Ilegacy tests/test_construction_invariance.cpp -o $(BUILD)/test_construction_invariance
	./$(BUILD)/test_construction_invariance

clean:
	rm -rf $(BUILD)
