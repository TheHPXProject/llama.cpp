# Converts a model's weights to the layout of the Tensix cores
set(TARGET llama-tensix-weights)
set(TENSIX ${PROJECT_SOURCE_DIR}/ggml/src/ggml-tensix)
add_executable(${TARGET} tensix-weights.cpp ${TENSIX}/weights.cpp ${TENSIX}/parallel.cpp)
target_include_directories(${TARGET} PRIVATE ${TENSIX} ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PRIVATE llama ggml Threads::Threads)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
