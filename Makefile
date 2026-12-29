PYTHON ?= python3
.PHONY: check python-test cpp-test data clean
check: python-test cpp-test
python-test:
	PYTHONPATH=evoquant/python $(PYTHON) -m unittest discover -s evoquant/tests
cpp-test:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
	cmake --build build --parallel 4
	ctest --test-dir build --output-on-failure
data:
	$(PYTHON) datasets/scripts/get_data.py all
clean:
	rm -rf build
