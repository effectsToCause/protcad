# Embed Metal shader sources into a single C++ header as raw string literals.
# Invoked at build time via: cmake -DENERGY_SRC=... -DOPT_SRC=... -DOUT_HEADER=... -P embed_metal.cmake

file(READ "${ENERGY_SRC}" _energy_code)
file(READ "${OPT_SRC}" _opt_code)

get_filename_component(_out_dir "${OUT_HEADER}" DIRECTORY)
file(MAKE_DIRECTORY "${_out_dir}")

string(CONCAT _final_content
  "// Auto-generated from kernels/metal/*.metal -- do not edit directly.\n"
  "#pragma once\n\n"
  "namespace protcad {\n\n"
  "inline constexpr const char* kMetalEnergyShaderSource = R\"PROTCAD_MSL(\n"
  "${_energy_code}"
  "\n)PROTCAD_MSL\";\n\n"
  "inline constexpr const char* kMetalOptimizerShaderSource = R\"PROTCAD_MSL(\n"
  "${_opt_code}"
  "\n)PROTCAD_MSL\";\n\n"
  "}  // namespace protcad\n"
)

# Only rewrite if content changed so rebuilds stay fast
set(_write_file TRUE)
if(EXISTS "${OUT_HEADER}")
  file(READ "${OUT_HEADER}" _existing)
  if(_existing STREQUAL _final_content)
    set(_write_file FALSE)
  endif()
endif()

if(_write_file)
  file(WRITE "${OUT_HEADER}" "${_final_content}")
endif()
