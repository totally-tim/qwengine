add_executable(test_nvfp4_moe test_nvfp4_moe.cu)
qwengine_internal_includes(test_nvfp4_moe)
target_link_libraries(test_nvfp4_moe PRIVATE
  qwengine_kernels_moe
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME nvfp4_moe COMMAND test_nvfp4_moe)

add_executable(test_ple_and_kernels test_ple_and_kernels.cu)
qwengine_internal_includes(test_ple_and_kernels)
target_link_libraries(test_ple_and_kernels PRIVATE
  qwengine_kernels_ple
  qwengine_kernels_gr
  qwengine_kernels_gdn
  qwengine_kernels_qsa
  qwengine_kernels_head
  qwengine_kernels_linear
  qwengine_io
  qwengine_core
  CUDA::cudart)
add_test(NAME ple_and_kernels COMMAND test_ple_and_kernels)

add_executable(test_gr_gdn_ple_fusion test_gr_gdn_ple_fusion.cu)
qwengine_internal_includes(test_gr_gdn_ple_fusion)
target_link_libraries(test_gr_gdn_ple_fusion PRIVATE
  qwengine_kernels_gr
  qwengine_kernels_gdn
  qwengine_kernels_ple
  qwengine_kernels_linear
  qwengine_io
  qwengine_core
  CUDA::cudart)
add_test(NAME gr_gdn_ple_fusion COMMAND test_gr_gdn_ple_fusion)

add_executable(test_text_and_spec test_text_and_spec.cpp)
qwengine_internal_includes(test_text_and_spec)
target_link_libraries(test_text_and_spec PRIVATE
  qwengine_text
  qwengine_speculation
  qwengine_serve_protocol)
add_test(NAME text_and_spec COMMAND test_text_and_spec)

add_executable(test_structured_output test_structured_output.cpp)
qwengine_internal_includes(test_structured_output)
target_link_libraries(test_structured_output PRIVATE
  qwengine_text
  qwengine_serve_protocol
  qwengine::json)
add_test(NAME structured_output COMMAND test_structured_output)

add_executable(test_dflash2 test_dflash2.cu)
qwengine_internal_includes(test_dflash2)
target_link_libraries(test_dflash2 PRIVATE
  qwengine_kernels_dflash
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME dflash2 COMMAND test_dflash2)

add_executable(test_loop test_loop.cu)
qwengine_internal_includes(test_loop)
target_link_libraries(test_loop PRIVATE
  qwengine_model
  qwengine_kernels_loop
  qwengine_kernels_gdn
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME loop COMMAND test_loop)

add_executable(test_draft_shape test_draft_shape.cu)
qwengine_internal_includes(test_draft_shape)
target_link_libraries(test_draft_shape PRIVATE
  qwengine_core
  CUDA::cudart)
add_test(NAME draft_shape COMMAND test_draft_shape)

if(TARGET qwengine_comm)
  add_executable(test_comm_cpu test_comm_cpu.cpp)
  qwengine_internal_includes(test_comm_cpu)
  target_link_libraries(test_comm_cpu PRIVATE qwengine_comm)
  add_test(NAME comm_cpu COMMAND test_comm_cpu)
endif()

if(TARGET qwengine_cache)
  add_executable(test_radix_scheduler test_radix_scheduler.cpp)
  qwengine_internal_includes(test_radix_scheduler)
  target_link_libraries(test_radix_scheduler PRIVATE qwengine_cache)
  add_test(NAME radix_scheduler COMMAND test_radix_scheduler)

  add_executable(test_spec_tree test_spec_tree.cpp)
  qwengine_internal_includes(test_spec_tree)
  target_link_libraries(test_spec_tree PRIVATE qwengine_cache qwengine_io qwengine_core)
  add_test(NAME spec_tree COMMAND test_spec_tree)
endif()

add_executable(test_qsa_prefill test_qsa_prefill.cu)
qwengine_internal_includes(test_qsa_prefill)
target_link_libraries(test_qsa_prefill PRIVATE
  qwengine_kernels_qsa
  qwengine_kernels_gdn
  qwengine_kernels_ple
  qwengine_core
  CUDA::cudart)
add_test(NAME qsa_prefill COMMAND test_qsa_prefill)

add_executable(test_vision_determinism test_vision_determinism.cu)
qwengine_internal_includes(test_vision_determinism)
target_link_libraries(test_vision_determinism PRIVATE
  qwengine_kernels_vision
  qwengine_core
  CUDA::cudart)
add_test(NAME vision_determinism COMMAND test_vision_determinism)

add_executable(test_spec_tree_gpu test_spec_tree_gpu.cu)
qwengine_internal_includes(test_spec_tree_gpu)
target_link_libraries(test_spec_tree_gpu PRIVATE
  qwengine_model
  qwengine_kernels_ple
  qwengine_kernels_gdn
  qwengine_kernels_qsa
  qwengine_kernels_head
  qwengine_kernels_dflash
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME spec_tree_gpu COMMAND test_spec_tree_gpu)
