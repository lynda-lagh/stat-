# Compiler
CXX = g++

# Compiler flags
CXXFLAGS = -std=c++11 -Wall -O3 -I./include

# Source files
SOURCES = src/main.cpp src/Matrix.cpp src/CSVReader.cpp src/DataProcessor.cpp src/PCA.cpp src/LinearRegression.cpp

# Object files
OBJECTS = $(SOURCES:.cpp=.o)

# Executable name
TARGET = acpr

# Default target
all: $(TARGET)

# Link
$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(OBJECTS)
	@echo "Build complete! Run with: ./$(TARGET)"

# Compile
%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Clean
clean:
	rm -f $(OBJECTS) $(TARGET)
	@echo "Clean complete!"

# Run
run: $(TARGET)
	./$(TARGET)

.PHONY: all clean run
