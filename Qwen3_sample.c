#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "hdal.h"
#include "hd_debug.h"
#include "vendor_ai.h"
#include "vendor_ai_cpu/vendor_ai_cpu.h"

#if defined(_NVT_NVR_SDK_)
#include <comm/nvtmem_if.h>
#include <sys/ioctl.h>
#endif

#if defined(_BSP_NA51068_) || defined(_BSP_NA51090_)
#include "vendor_common.h"
#endif

// platform dependent
#if defined(__LINUX)
#include <signal.h>
#include <pthread.h>
#define MAIN(argc, argv) 		int main(int argc, char** argv)
#define GETCHAR()				getchar()
#else
#include <FreeRTOS_POSIX.h>
#include <FreeRTOS_POSIX/signal.h>
#include <FreeRTOS_POSIX/pthread.h>
#include <kwrap/util.h>
#define sleep(x)    			vos_util_delay_ms(1000*(x))
#define msleep(x)    			vos_util_delay_ms(x)
#define usleep(x)   			vos_util_delay_us(x)
#include <kwrap/examsys.h>
#define MAIN(argc, argv) 		EXAMFUNC_ENTRY(ai3_net, argc, argv)
#define GETCHAR()				NVT_EXAMSYS_GETCHAR()
#endif

#define DEBUG_MENU 					1

//dump net-info (啟用以查看模型輸入輸出資訊)
#define DBG_IO_BUF_INFO_DUMP        1

//dump net-version (啟用以查看模型版本)
#define DBG_MODEL_VERSION			1

//dump net i/o buffer inside proc
#define DBG_OUT_DUMP                0

//dump performance inside proc
#define DBG_TIME_DUMP               0
#define DBG_BW_DUMP                 0
#define DBG_PERF_DUMP               0

//dump performance with begin-end range
#define DBG_PERF_TIME_UT            0
#define DBG_PERF_TIME_UT2           0

//dump net result
#define DUMP_POSTPROC_INFO			1

///////////////////////////////////////////////////////////////////////////////

#define USE_DDR						DDR_ID0

#define FREE_RUN					0

#define NET_PATH_ID					UINT32

#define VENDOR_AI_CFG  				0x000f0000

///////////////////////////////////////////////////////////////////////////////

/*-----------------------------------------------------------------------------*/
/* Type Definitions                                                            */
/*-----------------------------------------------------------------------------*/

typedef struct _MEM_PARM {
	UINTPTR pa;
	UINTPTR va;
	UINT32 size;
	UINTPTR blk;
} MEM_PARM;

// === LLM 定義 ===
#define LLM_NUM_LAYERS 28

// 注意：以下是從 ONNX 模型的原始維度，但實際使用時會根據 AI3 模型的量化格式動態調整
// 模型可能已被 Novaic Convertor 量化，實際格式由 vendor_ai3_net_get() 返回

// Input 0: input_ids shape: [1, 320, 1024] (ONNX 原始)
#define INPUT_IDS_SHAPE_N 1
#define INPUT_IDS_SHAPE_T 1
#define INPUT_IDS_SHAPE_D 1024

// Input 1: attention_mask shape: [1, 16, 320, 640] (ONNX 原始)
#define ATTENTION_MASK_SHAPE_N 1
#define ATTENTION_MASK_SHAPE_HEAD 16
#define ATTENTION_MASK_SHAPE_T 1
#define ATTENTION_MASK_SHAPE_D 2

// Input 2: position_ids shape: [1, 320] (ONNX 原始)
#define POSITION_IDS_SHAPE_N 1
#define POSITION_IDS_SHAPE_T 1

// KV-Cache shape: [N, HEAD, T, D] = [1, 8, 640, 128] (ONNX 原始)
#define KV_CACHE_SHAPE_N 1
#define KV_CACHE_SHAPE_HEAD 8
#define KV_CACHE_SHAPE_T 1
#define KV_CACHE_SHAPE_D 128

// Output shape: [N, T, D] = [1, 320, 151936] (ONNX 原始)
#define LLM_OUTPUT_SHAPE_N 1
#define LLM_OUTPUT_SHAPE_T 1
#define LLM_OUTPUT_SHAPE_D 151936

// 最大緩衝區大小（使用最大可能的元素大小來分配）
// 實際格式可能是量化後的 int8/int16，但我們先分配足夠的空間
#define MAX_ELEM_SIZE 4  // 最大 float32/int32

#define INPUT_IDS_BUF_SIZE (INPUT_IDS_SHAPE_N * INPUT_IDS_SHAPE_T * INPUT_IDS_SHAPE_D * MAX_ELEM_SIZE)
#define ATTENTION_MASK_BUF_SIZE (ATTENTION_MASK_SHAPE_N * ATTENTION_MASK_SHAPE_HEAD * ATTENTION_MASK_SHAPE_T * ATTENTION_MASK_SHAPE_D * MAX_ELEM_SIZE)
#define POSITION_IDS_BUF_SIZE (POSITION_IDS_SHAPE_N * POSITION_IDS_SHAPE_T * MAX_ELEM_SIZE)
#define KV_CACHE_BUF_SIZE (KV_CACHE_SHAPE_N * KV_CACHE_SHAPE_HEAD * KV_CACHE_SHAPE_T * KV_CACHE_SHAPE_D * MAX_ELEM_SIZE)
#define LLM_OUTPUT_BUF_SIZE (LLM_OUTPUT_SHAPE_N * LLM_OUTPUT_SHAPE_T * LLM_OUTPUT_SHAPE_D * MAX_ELEM_SIZE)

// Total inputs: 3 (input_ids, attention_mask, position_ids) + 48 (24 layers * 2 for past K and V)
// Total outputs: 1 (logits) + 48 (24 layers * 2 for new K and V)
#define LLM_TOTAL_INPUTS (3 + LLM_NUM_LAYERS * 2)
#define LLM_TOTAL_OUTPUTS (1 + LLM_NUM_LAYERS * 2)

typedef struct _KV_CACHE {
	MEM_PARM k_mem;
	MEM_PARM v_mem;
} KV_CACHE;

static KV_CACHE g_kv_cache[LLM_NUM_LAYERS];
static MEM_PARM g_input_ids_mem;
static MEM_PARM g_attention_mask_mem;
static MEM_PARM g_position_ids_mem;
static MEM_PARM g_embedding_weight_mem;  // Embedding weight matrix [151936, 320]
// static MEM_PARM g_output_logits_mem;

// 全局變量：用於自回歎生成
static VENDOR_AI3_BUF g_last_logits_buf = {0};  // 保存最新的 logits 輸出
static INT32 g_generated_tokens[320];  // 生成的 tokens
static INT32 g_num_generated = 0;       // 已生成的 token 數量

/*-----------------------------------------------------------------------------*/
/* Global Functions                                                             */
/*-----------------------------------------------------------------------------*/

static HD_RESULT convert_input_embeddings_to_fixed(void);

static HD_RESULT mem_alloc(MEM_PARM *mem_parm, CHAR *name, UINT32 size)
{
	HD_RESULT ret = HD_OK;
	UINTPTR pa   = 0;
	void  *va   = NULL;

	//alloc private pool
	ret = hd_common_mem_alloc(name, &pa, (void **)&va, size, USE_DDR);
	if (ret != HD_OK) {
		return ret;
	}

	mem_parm->pa   = pa;
	mem_parm->va   = (UINTPTR)va;
	mem_parm->size = size;
	mem_parm->blk  = (UINTPTR)-1;

	return HD_OK;
}

static HD_RESULT mem_free(MEM_PARM *mem_parm)
{
	HD_RESULT ret = HD_OK;

	//free private pool
	ret =  hd_common_mem_free(mem_parm->pa, (void *)mem_parm->va);
	if (ret != HD_OK) {
		return ret;
	}

	mem_parm->pa = 0;
	mem_parm->va = 0;
	mem_parm->size = 0;
	mem_parm->blk = (UINT32)-1;

	return HD_OK;
}

static HD_RESULT mem_load(MEM_PARM *mem_parm, const char *filename)
{
	FILE *fd;
	UINT32 file_size = 0, read_size = 0;

	fd = fopen(filename, "rb");
	if (!fd) {
		printf("Failed to open file: %s\n", filename);
		return HD_ERR_FAIL;
	}

	fseek(fd, 0, SEEK_END);
	file_size = ftell(fd);
	fseek(fd, 0, SEEK_SET);

	if (file_size > mem_parm->size) {
		printf("File size %u exceeds buffer size %u\n", file_size, mem_parm->size);
		fclose(fd);
		return HD_ERR_FAIL;
	}

	read_size = fread((void *)mem_parm->va, 1, file_size, fd);
	if (read_size != file_size) {
		printf("Read size mismatch: %u vs %u\n", read_size, file_size);
		fclose(fd);
		return HD_ERR_FAIL;
	}

	fclose(fd);
	hd_common_mem_flush_cache((void *)mem_parm->va, mem_parm->size);
	return HD_OK;
}

// LLM KV-Cache 函式
// 根據文檔: KV-Cache 是在應用程式層實作的,需要手動管理輸入/輸出迴傳
static void alloc_kv_cache(void)
{
	for (int i = 0; i < LLM_NUM_LAYERS; ++i) {
		CHAR k_name[32], v_name[32];
		snprintf(k_name, 32, "kv_k_layer%d", i);
		snprintf(v_name, 32, "kv_v_layer%d", i);

		mem_alloc(&g_kv_cache[i].k_mem, k_name, KV_CACHE_BUF_SIZE);
		mem_alloc(&g_kv_cache[i].v_mem, v_name, KV_CACHE_BUF_SIZE);

		// 第一次推論時,past_key_values 初始化為 0
		memset((void*)g_kv_cache[i].k_mem.va, 0, KV_CACHE_BUF_SIZE);
		memset((void*)g_kv_cache[i].v_mem.va, 0, KV_CACHE_BUF_SIZE);

		// 【關鍵】根據文檔: CPU 寫入後必須 flush cache
		hd_common_mem_flush_cache((void*)g_kv_cache[i].k_mem.va, KV_CACHE_BUF_SIZE);
		hd_common_mem_flush_cache((void*)g_kv_cache[i].v_mem.va, KV_CACHE_BUF_SIZE);
	}
	printf("Allocated and initialized kv-cache for %d layers (zero-initialized)\n", LLM_NUM_LAYERS);
}

static void free_kv_cache(void)
{
	for (int i = 0; i < LLM_NUM_LAYERS; ++i) {
		mem_free(&g_kv_cache[i].k_mem);
		mem_free(&g_kv_cache[i].v_mem);
	}
}

static HD_RESULT load_input_ids(const char *filename)
{
	HD_RESULT ret;

	// 【重要】分配 input_ids buffer
	// 緩衝區使用最大可能大小，但實際模型可能期望量化格式
	//
	// 模型格式檢查：程式會在執行時印出實際期望的格式
	// [DEBUG] Model expects input[0]: fmt=0xXXXXXXXX
	//
	// 常見格式：
	// - 0xa1200000 = int32 (4 bytes/element) → 檔案需 1*320*1024*4 = 1,310,720 bytes
	// - 0xa1080700 = int8  (1 byte/element)  → 檔案需 1*320*1024*1 = 327,680 bytes
	//
	// ⚠️  輸入檔案必須符合模型期望的格式和大小！

	ret = mem_alloc(&g_input_ids_mem, "input_ids", INPUT_IDS_BUF_SIZE);
	if (ret != HD_OK) {
		printf("Failed to allocate input_ids buffer\n");
		return ret;
	}

	// 從檔案載入 input_ids
	ret = mem_load(&g_input_ids_mem, filename);
	if (ret != HD_OK) {
		printf("Failed to load input_ids from %s\n", filename);
		mem_free(&g_input_ids_mem);
		return ret;
	}

	printf("Loaded input_ids from %s (buffer size: %u bytes)\n", filename, INPUT_IDS_BUF_SIZE);
	printf("  ⚠️  Ensure input file matches model's expected format (check debug output)\n");
	return HD_OK;
}

static HD_RESULT load_attention_mask(const char *filename)
{
	HD_RESULT ret;
	UINT32 total_elements;

	// 分配 attention_mask buffer: [1, 16, 320, 640]
	ret = mem_alloc(&g_attention_mask_mem, "attention_mask", ATTENTION_MASK_BUF_SIZE);
	if (ret != HD_OK) {
		printf("Failed to allocate attention_mask buffer\n");
		return ret;
	}

	// 從檔案載入 attention_mask（float32）
	ret = mem_load(&g_attention_mask_mem, filename);
	if (ret != HD_OK) {
		printf("Failed to load attention_mask from %s\n", filename);
		mem_free(&g_attention_mask_mem);
		return ret;
	}

	printf("Loaded attention_mask from %s\n", filename);
	printf("  Shape: [%d, %d, %d, %d]\n",
	       ATTENTION_MASK_SHAPE_N, ATTENTION_MASK_SHAPE_HEAD,
	       ATTENTION_MASK_SHAPE_T, ATTENTION_MASK_SHAPE_D);

	// 轉換 float32 → int8 fixed-point
	// 格式: int8 (sign=1, int=7, frac=0)
	// 根據 model_input_spec，所有 input 的量化參數：scale_ratio=1.0, zero_point=0
	total_elements = ATTENTION_MASK_SHAPE_N * ATTENTION_MASK_SHAPE_HEAD *
	                  ATTENTION_MASK_SHAPE_T * ATTENTION_MASK_SHAPE_D;

	FLOAT *float_buf = (FLOAT *)g_attention_mask_mem.va;
	HD_VIDEO_PXLFMT out_fmt = HD_VIDEO_PXLFMT_AI_SINT8;

	ret = vendor_ai_cpu_util_float2fixed(
		float_buf,           // input: float32 buffer
		1.0f,                // scale_ratio = 1.0
		float_buf,           // output: overwrites input buffer
		out_fmt,             // output format: int8 fixed-point
		total_elements,      // num_elements
		0                    // zero_point = 0
	);

	if (ret != HD_OK) {
		printf("Failed to convert attention_mask float32 to int8\n");
		mem_free(&g_attention_mask_mem);
		return ret;
	}

	printf("✓ Converted attention_mask to int8 fixed-point\n");
	printf("  Format: 0x%x (int8 signed fixed-point)\n", out_fmt);
	printf("  Buffer size: %u bytes\n", g_attention_mask_mem.size);

	// Flush cache
	hd_common_mem_flush_cache((VOID *)g_attention_mask_mem.va, g_attention_mask_mem.size);

	return HD_OK;
}static HD_RESULT load_position_ids(const char *filename)
{
	HD_RESULT ret;

	// 分配 position_ids buffer: [1, 320] int32
	ret = mem_alloc(&g_position_ids_mem, "position_ids", POSITION_IDS_BUF_SIZE);
	if (ret != HD_OK) {
		printf("Failed to allocate position_ids buffer\n");
		return ret;
	}

	// 從檔案載入 position_ids
	ret = mem_load(&g_position_ids_mem, filename);
	if (ret != HD_OK) {
		printf("Failed to load position_ids from %s\n", filename);
		mem_free(&g_position_ids_mem);
		return ret;
	}

	printf("Loaded position_ids from %s\n", filename);
	printf("  Shape: [%d, %d]\n", POSITION_IDS_SHAPE_N, POSITION_IDS_SHAPE_T);
	printf("  Expected type: int32 (4 bytes per element)\n");
	printf("  Buffer size: %u bytes\n", POSITION_IDS_BUF_SIZE);
	printf("  Expected file size: %u bytes\n",
	       POSITION_IDS_SHAPE_N * POSITION_IDS_SHAPE_T * sizeof(INT32));
	printf("  Note: 1=padding, non-1=actual position index\n");
	printf("  ⚠️  Ensure file is int32 binary format\n");
	return HD_OK;
}

static HD_RESULT load_embedding_weights(const char *filename)
{
	HD_RESULT ret;

	// 分配 embedding weight buffer: [151936, 1024] float32
	// 大小：151936 * 1024 * 4 = 622,387,200 bytes ≈ 593 MB
	UINT32 embedding_buf_size = 151936 * 1024 * sizeof(FLOAT);

	ret = mem_alloc(&g_embedding_weight_mem, "embedding_weights", embedding_buf_size);
	if (ret != HD_OK) {
		printf("Failed to allocate embedding_weights buffer (%u bytes)\n", embedding_buf_size);
		return ret;
	}

	// 從檔案載入 embedding weights
	ret = mem_load(&g_embedding_weight_mem, filename);
	if (ret != HD_OK) {
		printf("Failed to load embedding_weights from %s\n", filename);
		mem_free(&g_embedding_weight_mem);
		return ret;
	}

	printf("Loaded embedding_weights from %s\n", filename);
	printf("  Shape: [151936, 1024]\n");
	printf("  Type: float32 (4 bytes per element)\n");
	printf("  Buffer size: %u bytes (%.2f MB)\n", embedding_buf_size, embedding_buf_size / (1024.0 * 1024.0));
	printf("  Expected file size: %u bytes\n", 151936 * 1024 * sizeof(FLOAT));
	return HD_OK;
}

static HD_RESULT get_embedding_vector(INT32 token_id, FLOAT *out_embedding, UINT32 embedding_dim)
{
	// 驗證 token_id 在有效範圍內 [0, 151935]
	if (token_id < 0 || token_id >= 151936) {
		printf("Invalid token_id: %d (must be in [0, 151935])\n", token_id);
		return HD_ERR_BAD_DATA;
	}

	if (out_embedding == NULL) {
		printf("Invalid output embedding buffer pointer\n");
		return HD_ERR_INV_PTR;
	}

	// 從嵌入權重矩陣 g_embedding_weight_mem 中查詢
	// 形狀：[151936, 1024] float32
	// 存儲順序：行優先（row-major）
	FLOAT *embedding_weights = (FLOAT *)g_embedding_weight_mem.va;
	UINT32 embedding_offset = token_id * embedding_dim;

	// 複製該 token 的嵌入向量
	memcpy(out_embedding, &embedding_weights[embedding_offset], embedding_dim * sizeof(FLOAT));

	return HD_OK;
}

static HD_RESULT setup_llm_ai3_inputs(VENDOR_AI3_BUF *ai3_inputs, UINT32 proc_id,
                                       VENDOR_AI3_NET_INFO *net_info, UINT32 *in_path_list)
{
	HD_RESULT ret = HD_OK;
	VENDOR_AI3_BUF model_input_spec;

	// === 關鍵修正：先向模型查詢期望的輸入規格 ===
	// 根據 NotebookLM 文檔，我們必須先用 vendor_ai3_net_get() 取得模型期望的維度
	// 然後讓我們的緩衝區結構完全匹配這些規格

	for (UINT32 i = 0; i < net_info->in_buf_cnt; i++) {
		// 向模型查詢第 i 個輸入的期望規格
		memset(&model_input_spec, 0, sizeof(VENDOR_AI3_BUF));
		ret = vendor_ai3_net_get(proc_id, in_path_list[i], &model_input_spec);
		if (ret != HD_OK) {
			printf("Failed to get model input[%u] specification, ret=%d\n", i, ret);
			return ret;
		}
		printf("[DEBUG] Model expects input[%u]:\n", i);
		printf("  w=%u h=%u c=%u batch=%u\n",
		       model_input_spec.width, model_input_spec.height,
		       model_input_spec.channel, model_input_spec.batch_num);
		printf("  fmt=0x%x size=%u\n",
		       model_input_spec.fmt, model_input_spec.size);
		printf("  scale_ratio=%.6f zero_point=%d\n",
		       model_input_spec.scale_ratio, model_input_spec.zero_point);

		// 現在按照模型的期望設定我們的緩衝區
		ai3_inputs[i].sign = MAKEFOURCC('A','B','U','F');

		// 設定緩衝區的記憶體位址和大小
		if (i == 0) {
			// Input 0: input_ids
			ai3_inputs[0].pa = g_input_ids_mem.pa;
			ai3_inputs[0].va = g_input_ids_mem.va;
			ai3_inputs[0].size = INPUT_IDS_BUF_SIZE;
		} else if (i == 1) {
			// Input 1: attention_mask
			ai3_inputs[1].pa = g_attention_mask_mem.pa;
			ai3_inputs[1].va = g_attention_mask_mem.va;
			ai3_inputs[1].size = ATTENTION_MASK_BUF_SIZE;
		} else if (i == 2) {
			// Input 2: position_ids
			ai3_inputs[2].pa = g_position_ids_mem.pa;
			ai3_inputs[2].va = g_position_ids_mem.va;
			ai3_inputs[2].size = POSITION_IDS_BUF_SIZE;
		} else {
			// Input 3-50: past_key_values (KV cache)
			UINT32 kv_idx = i - 3;
			UINT32 layer_idx = kv_idx / 2;
			UINT32 is_value = kv_idx % 2;

			if (is_value) {
				ai3_inputs[i].pa = g_kv_cache[layer_idx].v_mem.pa;
				ai3_inputs[i].va = g_kv_cache[layer_idx].v_mem.va;
			} else {
				ai3_inputs[i].pa = g_kv_cache[layer_idx].k_mem.pa;
				ai3_inputs[i].va = g_kv_cache[layer_idx].k_mem.va;
			}
			ai3_inputs[i].size = KV_CACHE_BUF_SIZE;
		}

		// 【關鍵】使用模型期望的維度規格，而不是我們自己假設的
		ai3_inputs[i].fmt = model_input_spec.fmt;
		ai3_inputs[i].width = model_input_spec.width;
		ai3_inputs[i].height = model_input_spec.height;
		ai3_inputs[i].channel = model_input_spec.channel;
		ai3_inputs[i].batch_num = model_input_spec.batch_num;
	}

	return ret;
}

/*-----------------------------------------------------------------------------*/
/* Input Functions (LLM - 不需處理影像)                                        */
/*-----------------------------------------------------------------------------*/

typedef struct _NET_IN_CONFIG {
	CHAR input_filename[256];
	CHAR attention_mask_filename[256];
	CHAR position_ids_filename[256];
	CHAR embedding_weight_filename[256];
} NET_IN_CONFIG;

typedef struct _NET_IN {
	NET_IN_CONFIG in_cfg;
	UINT32 in_id;
} NET_IN;

static NET_IN g_in[16] = {0};

static HD_RESULT input_init(void)
{
	HD_RESULT ret = HD_OK;
	for (int i = 0; i < 16; i++) {
		g_in[i].in_id = i;
	}
	return ret;
}

static HD_RESULT input_uninit(void)
{
	return HD_OK;
}

static HD_RESULT input_set_config(NET_PATH_ID in_path, NET_IN_CONFIG *p_in_cfg)
{
	NET_IN *p_net = g_in + in_path;
	memcpy(&p_net->in_cfg, p_in_cfg, sizeof(NET_IN_CONFIG));
	printf("in_path(%u) configuration:\n", in_path);
	printf("  - input_ids: %s\n", p_net->in_cfg.input_filename);
	printf("  - attention_mask: %s\n", p_net->in_cfg.attention_mask_filename);
	printf("  - position_ids: %s\n", p_net->in_cfg.position_ids_filename);
	printf("  - embedding_weights: %s\n", p_net->in_cfg.embedding_weight_filename);
	return HD_OK;
}

static HD_RESULT input_open(NET_PATH_ID in_path)
{
	NET_IN *p_net = g_in + in_path;
	HD_RESULT ret;

	// 載入 input_ids
	ret = load_input_ids(p_net->in_cfg.input_filename);
	if (ret != HD_OK) {
		printf("in_path(%u) Failed to load input_ids\n", in_path);
		return ret;
	}

	// 載入 attention_mask
	ret = load_attention_mask(p_net->in_cfg.attention_mask_filename);
	if (ret != HD_OK) {
		printf("in_path(%u) Failed to load attention_mask\n", in_path);
		return ret;
	}

	// 載入 position_ids
	ret = load_position_ids(p_net->in_cfg.position_ids_filename);
	if (ret != HD_OK) {
		printf("in_path(%u) Failed to load position_ids\n", in_path);
		return ret;
	}

	// 載入 embedding weights [151936, 1024] float32
	// 用於 auto-regressive loop 中的 token → embedding 查詢
	ret = load_embedding_weights(p_net->in_cfg.embedding_weight_filename);
	if (ret != HD_OK) {
		printf("in_path(%u) Failed to load embedding weights\n", in_path);
		return ret;
	}

	// 分配 kv-cache
	alloc_kv_cache();

	// 【重要】轉換 float32 embeddings 到 int8 fixed-point 格式
	ret = convert_input_embeddings_to_fixed();
	if (ret != HD_OK) {
		printf("in_path(%u) Failed to convert input embeddings\n", in_path);
		return ret;
	}

	return HD_OK;
}

static HD_RESULT input_close(NET_PATH_ID in_path)
{
	// 釋放 kv-cache
	free_kv_cache();

	// 釋放 input_ids
	if (g_input_ids_mem.va) {
		mem_free(&g_input_ids_mem);
	}

	// 釋放 attention_mask
	if (g_attention_mask_mem.va) {
		mem_free(&g_attention_mask_mem);
	}

	// 釋放 position_ids
	if (g_position_ids_mem.va) {
		mem_free(&g_position_ids_mem);
	}

	// 釋放 embedding weights
	if (g_embedding_weight_mem.va) {
		mem_free(&g_embedding_weight_mem);
	}

	return HD_OK;
}

static HD_RESULT input_start(NET_PATH_ID in_path)
{
	return HD_OK;
}

static HD_RESULT input_stop(NET_PATH_ID in_path)
{
	return HD_OK;
}

///////////////////////////////////////////////////////////////////////////////

/*-----------------------------------------------------------------------------*/
/* Network Functions                                                             */
/*-----------------------------------------------------------------------------*/

typedef struct _NET_PROC_CONFIG {

	CHAR model_filename[256];
	INT32 binsize;
	void *p_share_model;

	CHAR label_filename[256];

} NET_PROC_CONFIG;

typedef struct _NET_PROC {

	NET_PROC_CONFIG net_cfg;
	MEM_PARM proc_mem;
	UINT32 proc_id;
	MEM_PARM rslt_mem;
	MEM_PARM io_mem;
	MEM_PARM intl_mem;
	MEM_PARM *out_mem;
	VENDOR_AI3_NET_INFO net_info;

} NET_PROC;

static NET_PROC g_net[16] = {0};

static INT32 _getsize_model(char *filename)
{
	FILE *bin_fd;
	UINT32 bin_size = 0;

	bin_fd = fopen(filename, "rb");
	if (!bin_fd) {
		printf("get bin(%s) size fail\n", filename);
		return (-1);
	}

	fseek(bin_fd, 0, SEEK_END);
	bin_size = ftell(bin_fd);
	fseek(bin_fd, 0, SEEK_SET);
	fclose(bin_fd);

	return bin_size;
}

static UINT32 _load_model(CHAR *filename, UINTPTR va)
{
	FILE  *fd;
	UINT32 file_size = 0, read_size = 0;
	const UINTPTR model_addr = va;
	//DBG_DUMP("model addr = %#lx\r\n", model_addr);

	fd = fopen(filename, "rb");
	if (!fd) {
		printf("load model(%s) fail\r\n", filename);
		return 0;
	}

	fseek(fd, 0, SEEK_END);
	file_size = ALIGN_CEIL_4(ftell(fd));
	fseek(fd, 0, SEEK_SET);

	read_size = fread((void *)model_addr, 1, file_size, fd);
	if (read_size != file_size) {
		printf("size mismatch, real = %d, idea = %d\r\n", (int)read_size, (int)file_size);
	}
	fclose(fd);

	printf("load model(%s) ok\r\n", filename);
	return read_size;
}


static HD_RESULT network_init(void)
{
	HD_RESULT ret = HD_OK;

	// call init
	{
		VENDOR_AI3_DEV_CFG dev_cfg = {0};

		ret = vendor_ai3_dev_init(&dev_cfg);
		if (ret != HD_OK) {
			printf("vendor_ai3_dev_init fail=%d\n", ret);
			return ret;
		}
	}
	// dump AI3 version
	{
		VENDOR_AI3_VER ai3_ver = {0};
		ret = vendor_ai3_dev_get(VENDOR_AI3_CFG_VER, &ai3_ver);
		if (ret != HD_OK) {
			printf("vendor_ai3_dev_get(CFG_VER) fail=%d\n", ret);
			return ret;
		}
		printf("vendor_ai version = %s\r\n", ai3_ver.vendor_ai_impl_version);
		printf("kflow_ai  version = %s\r\n", ai3_ver.kflow_ai_impl_version);
		printf("kdrv_ai   version = %s\r\n", ai3_ver.kdrv_ai_impl_version);
	}
	return ret;
}

static HD_RESULT network_uninit(void)
{
	HD_RESULT ret = HD_OK;

	ret = vendor_ai3_dev_uninit();
	if (ret != HD_OK) {
		printf("vendor_ai3_dev_uninit fail=%d\n", ret);
	}
	return ret;
}

INT32 network_mem_config(NET_PATH_ID net_path, HD_COMMON_MEM_INIT_CONFIG *p_mem_cfg, void *p_cfg)
{
	NET_PROC *p_net = g_net + net_path;
	NET_PROC_CONFIG *p_proc_cfg = (NET_PROC_CONFIG *)p_cfg;
#if defined(_NVT_NVR_SDK_)
	int sys_fd;
	struct nvtmem_hdal_base sys_hdal;
	uintptr_t hdal_start_addr0, hdal_start_addr1;

	sys_fd = open("/dev/nvtmem0", O_RDWR);
	if (sys_fd < 0) {
		printf("Error: cannot open /dev/nvtmem0 device.\n");
		exit(0);
	}
	if (ioctl(sys_fd, NVTMEM_GET_DTS_HDAL_BASE, &sys_hdal) < 0) {
		printf("PCIE_SYS_IOC_HDALBASE! \n");
		close(sys_fd);
		exit(0);
	}
	close(sys_fd);

	/* init ddr0 user_blk */
	hdal_start_addr0 = sys_hdal.base[0];
	p_mem_cfg->pool_info[0].start_addr = hdal_start_addr0;
	p_mem_cfg->pool_info[0].blk_cnt = 1;
	p_mem_cfg->pool_info[0].blk_size = 200 * 1024 * 1024;
	p_mem_cfg->pool_info[0].type = HD_COMMON_MEM_USER_BLK;
	p_mem_cfg->pool_info[0].ddr_id = sys_hdal.ddr_id[0];
	printf("create ddr%d: hdal_memory(%#lx, %ldKB), usr_blk(%#lx, %dKB)\n", p_mem_cfg->pool_info[0].ddr_id,
			hdal_start_addr0, sys_hdal.size[0] / 1024, p_mem_cfg->pool_info[0].start_addr,
			p_mem_cfg->pool_info[0].blk_size * p_mem_cfg->pool_info[0].blk_cnt / 1024);

	/* init ddr1 user_blk, if ddr1 is exist */
	if (sys_hdal.size[1] != 0) {
		hdal_start_addr1 = sys_hdal.base[1];
		p_mem_cfg->pool_info[1].start_addr = hdal_start_addr1;
		p_mem_cfg->pool_info[1].blk_cnt = 1;
		p_mem_cfg->pool_info[1].blk_size = 200 * 1024 * 1024;
		p_mem_cfg->pool_info[1].type = HD_COMMON_MEM_USER_BLK;
		p_mem_cfg->pool_info[1].ddr_id = sys_hdal.ddr_id[1];
		printf("create ddr%d: hdal_memory(%#lx, %ldKB) usr_blk(%#lx, %dKB)\n", p_mem_cfg->pool_info[1].ddr_id,
				hdal_start_addr1, sys_hdal.size[1] / 1024, p_mem_cfg->pool_info[1].start_addr,
				p_mem_cfg->pool_info[1].blk_size * p_mem_cfg->pool_info[1].blk_cnt / 1024);
	} else {
		printf("create ddr1: hdal_memory(%#lx, %ldKB) is not exist\n", sys_hdal.base[1], sys_hdal.size[1] / 1024);
	}
	usleep(30000); // wait for printf completely
#endif

	memcpy((void *)&p_net->net_cfg, (void *)p_proc_cfg, sizeof(NET_PROC_CONFIG));
	if (strlen(p_net->net_cfg.model_filename) == 0) {
		printf("net_path(%u) input model is null\r\n", net_path);
		return HD_ERR_NG;
	}

	p_net->net_cfg.binsize = _getsize_model(p_net->net_cfg.model_filename);
	if (p_net->net_cfg.binsize <= 0) {
		printf("net_path(%u) input model is not exist?\r\n", net_path);
		return HD_ERR_NG;
	}

	printf("net_path(%u) set net_mem_cfg: model-file(%s), binsize=%d\r\n",
		net_path,
		p_net->net_cfg.model_filename,
		p_net->net_cfg.binsize);

	printf("net_path(%u) set net_mem_cfg: label-file(%s)\r\n",
		net_path,
		p_net->net_cfg.label_filename);

	return HD_OK;
}

static HD_RESULT network_set_config(NET_PATH_ID net_path, NET_PROC_CONFIG *p_proc_cfg)
{
	HD_RESULT ret = HD_OK;
	// nothing to set
	return ret;
}

static HD_RESULT network_alloc_io_buf(NET_PATH_ID net_path, UINT32 req_size)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + net_path;
	CHAR mem_name[23] ;
	snprintf(mem_name, 23, "ai_io_buf %u", net_path);

	ret = mem_alloc(&p_net->io_mem, mem_name, req_size);
	if (ret != HD_OK) {
		printf("net_path(%lu) alloc ai_io_buf fail\r\n", net_path);
		return HD_ERR_FAIL;
	}

	printf("alloc_io_buf: work buf, pa = %#lx, va = %#lx, size = %lu\r\n", p_net->io_mem.pa, p_net->io_mem.va, p_net->io_mem.size);

	return ret;
}

static HD_RESULT network_free_io_buf(NET_PATH_ID net_path)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + net_path;

	if (p_net->io_mem.pa && p_net->io_mem.va) {
		mem_free(&p_net->io_mem);
	}
	return ret;
}

static HD_RESULT network_alloc_intl_buf(NET_PATH_ID net_path, UINT32 req_size)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + net_path;

	CHAR mem_name[23] ;
	snprintf(mem_name, 23, "ai_ronly_buf %u", net_path);

	ret = mem_alloc(&p_net->intl_mem, mem_name, req_size);
	if (ret != HD_OK) {
		printf("net_path(%lu) alloc ai_ronly_buf fail\r\n", net_path);
		return HD_ERR_FAIL;
	}

	printf("alloc_intl_buf: internal buf, pa = %#lx, va = %#lx, size = %lu\r\n", p_net->intl_mem.pa, p_net->intl_mem.va, p_net->intl_mem.size);

	return ret;
}

static HD_RESULT network_free_intl_buf(NET_PATH_ID net_path)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + net_path;

	if (p_net->intl_mem.pa && p_net->intl_mem.va) {
		mem_free(&p_net->intl_mem);
	}
	return ret;
}

#if DBG_IO_BUF_INFO_DUMP
static HD_RESULT network_io_buf_info_dump_print_info(VENDOR_AI3_BUF_INFO *buf_info)
{
	printf("  +- name    = %s\r\n", buf_info->name);
	printf("  +- fmt     = 0x%08x\r\n", (unsigned int)buf_info->fmt);
	printf("    +- bits  = %d\r\n", HD_VIDEO_PXLFMT_BITS(buf_info->fmt));
	printf("    +- sign  = %d\r\n", HD_VIDEO_PXLFMT_SIGN(buf_info->fmt));
	printf("    +- int   = %d\r\n", HD_VIDEO_PXLFMT_INT(buf_info->fmt));
	printf("    +- frac  = %d\r\n", HD_VIDEO_PXLFMT_FRAC(buf_info->fmt));
	printf("  +- width   = %d\r\n", (int)buf_info->width);
	printf("  +- height  = %d\r\n", (int)buf_info->height);
	printf("  +- channel = %d\r\n", (int)buf_info->channel);
	printf("  +- batch   = %d\r\n", (int)buf_info->batch_num);
	printf("  +- time    = %d\r\n", (int)buf_info->time);
	printf("  +- layout  = %s\r\n", buf_info->layout);
	printf("\r\n");
	return HD_OK;
}

static HD_RESULT network_io_buf_info_dump(NET_PATH_ID net_path, VENDOR_AI3_CFG_BUF *model_buf)
{
	HD_RESULT ret = HD_OK;
	VENDOR_AI3_IO_BUF_INFO ai_io_info = {0};

	ai_io_info.model_buf.pa   = model_buf->pa;
	ai_io_info.model_buf.va   = model_buf->va;
	ai_io_info.model_buf.size = model_buf->size;

	// query in/out buffer count
	ret = vendor_ai3_dev_get(VENDOR_AI3_CFG_IO_CNT, &ai_io_info); // get in_buf_cnt & out_buf_cnt
	if (ret != HD_OK) {
		printf("net_path(%u) vendor_ai3_dev_get(VENDOR_AI3_CFG_IO_CNT) fail=%d\n", net_path, ret);
		return HD_ERR_FAIL;
	}
	printf("net_path(%u) in_buf_cnt = %d, out_buf_cnt = %d\r\n", net_path, (int)ai_io_info.in_buf_cnt, (int)ai_io_info.out_buf_cnt);

	// alloc context for in/out buffer info
	ai_io_info.in_buf_info  = (VENDOR_AI3_BUF_INFO *)malloc(sizeof(VENDOR_AI3_BUF_INFO) * ai_io_info.in_buf_cnt);
	ai_io_info.out_buf_info = (VENDOR_AI3_BUF_INFO *)malloc(sizeof(VENDOR_AI3_BUF_INFO) * ai_io_info.out_buf_cnt);
	if (ai_io_info.in_buf_info == NULL || ai_io_info.out_buf_info == NULL) {
		printf("net_path(%u) malloc in_buf_info/out_buf_info failed...\n", net_path);
		ret = HD_ERR_FAIL;
		goto free_context;
	}

	// query in/out buffer info
	vendor_ai3_dev_get(VENDOR_AI3_CFG_IO_INFO, &ai_io_info); // get in_buf_info & out_buf_info
	if (ret != HD_OK) {
		printf("net_path(%u) vendor_ai3_dev_get(VENDOR_AI3_CFG_IO_INFO) fail=%d\n", net_path, ret);
		ret = HD_ERR_FAIL;
		goto free_context;
	}

	// print in/out buffer info
	{
		UINT32 i = 0;
		// in
		for (i = 0; i < ai_io_info.in_buf_cnt ; i++) {
			printf("input [%d] =>\r\n", (int)i);
			network_io_buf_info_dump_print_info(&ai_io_info.in_buf_info[i]);
		}
		// out
		for (i = 0; i < ai_io_info.out_buf_cnt ; i++) {
			printf("output [%d] =>\r\n", (int)i);
			network_io_buf_info_dump_print_info(&ai_io_info.out_buf_info[i]);
		}
	}

free_context:
	// free context
	if (ai_io_info.in_buf_info) {
		free(ai_io_info.in_buf_info);
	}
	if (ai_io_info.out_buf_info) {
		free(ai_io_info.out_buf_info);
	}

	return ret;
}
#endif // DBG_IO_BUF_INFO_DUMP
#if DBG_MODEL_VERSION
static HD_RESULT network_version_dump(NET_PATH_ID net_path, VENDOR_AI3_CFG_BUF *model_buf){
	HD_RESULT ret = HD_OK;
	VENDOR_AI3_TOOL_VER ai_model_ver = {0};

	ai_model_ver.model_buf.pa   = model_buf->pa;
	ai_model_ver.model_buf.va   = model_buf->va;
	ai_model_ver.model_buf.size = model_buf->size;

	ret = vendor_ai3_dev_get(VENDOR_AI3_CFG_TOOLVER, &ai_model_ver); // get model version
	if (ret != HD_OK) {
		printf("net_path(%u) vendor_ai3_dev_get(VENDOR_AI3_CFG_TOOLVER) fail=%d\n", net_path, ret);
		return HD_ERR_FAIL;
	}
	printf("net_path(%u) tool gen version = %s\r\n", net_path, ai_model_ver.tool_version);

	return ret;
}
#endif // DBG_MODEL_VERSION
static HD_RESULT network_open(NET_PATH_ID net_path)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + net_path;
	UINT32 loadsize = 0;
	CHAR mem_name[23] ;

	snprintf(mem_name, 23, "model.bin %u", net_path);

	if (strlen(p_net->net_cfg.model_filename) == 0) {
		printf("net_path(%u) input model is null\r\n", net_path);
		return 0;
	}
	ret  =  mem_alloc(&p_net->proc_mem, mem_name,  p_net->net_cfg.binsize);
	if (ret != HD_OK) {
		printf("net_path(%u) mem_alloc model.bin fail=%d\n", net_path, ret);
		return HD_ERR_FAIL;
	}
	//load file
	loadsize = _load_model(p_net->net_cfg.model_filename, p_net->proc_mem.va);

	if (loadsize <= 0) {
		printf("net_path(%u) input model load fail: %s\r\n", net_path, p_net->net_cfg.model_filename);
		return 0;
	}

#if DBG_MODEL_VERSION
	// dump model version before open()
	ret = network_version_dump(net_path, (VENDOR_AI3_CFG_BUF *)&p_net->proc_mem);
	if (ret != HD_OK) {
		printf("net_path(%u) network_version_dump() fail=%d\n", net_path, ret);
		return HD_ERR_FAIL;
	}
#endif

#if DBG_IO_BUF_INFO_DUMP
	// query model in/out buffer info before open()
	ret = network_io_buf_info_dump(net_path, (VENDOR_AI3_CFG_BUF *)&p_net->proc_mem);
	if (ret != HD_OK) {
		printf("net_path(%u) network_io_buf_info_dump() fail=%d\n", net_path, ret);
		return HD_ERR_FAIL;
	}
#endif

	// query model info for WORKBUF/RONLYBUF size , then alloc WORKBUF/RONLYBUF
	{
		VENDOR_AI3_MODEL_INFO model_info = {0};

		model_info.model_buf.pa   = p_net->proc_mem.pa;
		model_info.model_buf.va   = p_net->proc_mem.va;
		model_info.model_buf.size = p_net->proc_mem.size;
#if DBG_OUT_DUMP
		model_info.ctrl |= (CTRL_BUF_DEBUG | CTRL_JOB_DEBUG | CTRL_JOB_DUMPOUT);
#endif
#if DBG_TIME_DUMP
		model_info.ctrl |= (CTRL_JOB_DEBUG | CTRL_JOB_PERFTIME);
#endif
#if DBG_BW_DUMP
		model_info.ctrl |= (CTRL_JOB_DEBUG | CTRL_JOB_PERFBW);
#endif
#if DBG_PERF_DUMP
		model_info.ctrl |= (CTRL_JOB_DEBUG | CTRL_JOB_PERFTIME | CTRL_JOB_PERFBW);
#endif
		ret = vendor_ai3_dev_get(VENDOR_AI3_CFG_MODEL_INFO, &model_info);
		if (ret != HD_OK) {
			printf("net_path(%u) vendor_ai3_dev_get(MODEL_INFO) fail=%d\n", net_path, ret);
			return HD_ERR_FAIL;
		}

		printf("model_info get => workbuf size = %d, ronlybuf size = %d\r\n", model_info.proc_mem.buf[AI3_PROC_BUF_WORKBUF].size, model_info.proc_mem.buf[AI3_PROC_BUF_RONLYBUF].size);

		// alloc WORKBUF/RONLYBUF
		ret = network_alloc_intl_buf(net_path, model_info.proc_mem.buf[AI3_PROC_BUF_RONLYBUF].size);
		if (ret != HD_OK) {
			printf("net_path(%u) alloc ronlybuf fail=%d\n", net_path, ret);
			return HD_ERR_FAIL;
		}

		ret = network_alloc_io_buf(net_path, model_info.proc_mem.buf[AI3_PROC_BUF_WORKBUF].size);
		if (ret != HD_OK) {
			printf("net_path(%u) alloc workbuf fail=%d\n", net_path, ret);
			return HD_ERR_FAIL;
		}
	}

	// call open()
	{
		VENDOR_AI3_PROC_CFG proc_cfg = {0};

		proc_cfg.model_buf.pa   = p_net->proc_mem.pa;
		proc_cfg.model_buf.va   = p_net->proc_mem.va;
		proc_cfg.model_buf.size = p_net->proc_mem.size;

		proc_cfg.proc_mem.buf[AI3_PROC_BUF_RONLYBUF].pa   = p_net->intl_mem.pa;
		proc_cfg.proc_mem.buf[AI3_PROC_BUF_RONLYBUF].va   = p_net->intl_mem.va;
		proc_cfg.proc_mem.buf[AI3_PROC_BUF_RONLYBUF].size = p_net->intl_mem.size;

		proc_cfg.proc_mem.buf[AI3_PROC_BUF_WORKBUF].pa   = p_net->io_mem.pa;
		proc_cfg.proc_mem.buf[AI3_PROC_BUF_WORKBUF].va   = p_net->io_mem.va;
		proc_cfg.proc_mem.buf[AI3_PROC_BUF_WORKBUF].size = p_net->io_mem.size;

		proc_cfg.plugin[AI3_PLUGIN_CPU] = vendor_ai_cpu1_get_engine();
#if DBG_OUT_DUMP
		proc_cfg.ctrl |= (CTRL_BUF_DEBUG | CTRL_JOB_DEBUG | CTRL_JOB_DUMPOUT);
#endif
#if DBG_TIME_DUMP
		proc_cfg.ctrl |= (CTRL_JOB_DEBUG | CTRL_JOB_PERFTIME);
#endif
#if DBG_BW_DUMP
		proc_cfg.ctrl |= (CTRL_JOB_DEBUG | CTRL_JOB_PERFBW);
#endif
#if DBG_PERF_DUMP
		proc_cfg.ctrl |= (CTRL_JOB_DEBUG | CTRL_JOB_PERFTIME | CTRL_JOB_PERFBW);
#endif
		ret = vendor_ai3_net_open(&p_net->proc_id, &proc_cfg, &p_net->net_info);
		if (ret != HD_OK) {
			printf("net_path(%u) vendor_ai3_net_open() fail=%d\n", net_path, ret);
			return HD_ERR_FAIL;
		} else {
			printf("net_path(%u) open success => get proc_id(%u)\r\n", net_path, p_net->proc_id);
		}
	}
	return ret;
}

static HD_RESULT network_close(NET_PATH_ID net_path)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + net_path;
	UINT32 proc_id = p_net->proc_id;
	UINT32 i;

	// close
	ret = vendor_ai3_net_close(proc_id);
	if (ret != HD_OK) {
		printf("net_path(%u), proc_id(%u) vendor_ai3_net_close fail=%d\n", net_path, proc_id, ret);
		return HD_ERR_FAIL;
	}

	if ((ret = network_free_intl_buf(net_path)) != HD_OK) {
		return ret;
	}

	if ((ret = network_free_io_buf(net_path)) != HD_OK) {
		return ret;
	}

	mem_free(&p_net->proc_mem);

	for (i = 0 ; i < p_net->net_info.out_buf_cnt; i++) {
		if(p_net->out_mem && p_net->out_mem[i].va)
			mem_free(&p_net->out_mem[i]);
	}
	if (p_net->out_mem) {
		free(p_net->out_mem);
	}

	memset(&p_net->net_info, 0, sizeof(VENDOR_AI3_NET_INFO));

	return ret;
}
///////////////////////////////////////////////////////////////////////////////

typedef struct _VIDEO_LIVEVIEW {

	// (1) input
	NET_IN_CONFIG net_in_cfg;
	NET_PATH_ID in_path;

	// (2) network
	NET_PROC_CONFIG net_proc_cfg;
	NET_PATH_ID net_path;
	pthread_t  proc_thread_id;
	UINT32 proc_start;
	UINT32 proc_exit;
	UINT32 proc_oneshot;
	UINT32 proc_oneshot_done;  // 新增：標記推論真正完成
} VIDEO_LIVEVIEW;

static HD_RESULT init_module(void)
{
	HD_RESULT ret;
	if ((ret = input_init()) != HD_OK) {
		return ret;
	}
	if ((ret = network_init()) != HD_OK) {
		return ret;
	}
	return HD_OK;
}

static HD_RESULT open_module(VIDEO_LIVEVIEW *p_stream)
{
	HD_RESULT ret;
	if ((ret = input_open(p_stream->in_path)) != HD_OK) {
		return ret;
	}
	if ((ret = network_open(p_stream->net_path)) != HD_OK) {
		return ret;
	}
	return HD_OK;
}

static HD_RESULT close_module(VIDEO_LIVEVIEW *p_stream)
{
	HD_RESULT ret;
	if ((ret = input_close(p_stream->in_path)) != HD_OK) {
		return ret;
	}
	if ((ret = network_close(p_stream->net_path)) != HD_OK) {
		return ret;
	}
	return HD_OK;
}

static HD_RESULT exit_module(void)
{
	HD_RESULT ret;
	if ((ret = input_uninit()) != HD_OK) {
		return ret;
	}
	if ((ret = network_uninit()) != HD_OK) {
		return ret;
	}
	return HD_OK;
}

uintptr_t get_post_buf(uint32_t size)
{
	uintptr_t buf = (uintptr_t)malloc(size);

	return buf;

}

VOID release_post_buf(VOID *ptr)
{
	if (ptr) {
		free(ptr);
	}
	return;
}
///////////////////////////////////////////////////////////////////////////////

static VOID *network_user_thread(VOID *arg);

#if DUMP_POSTPROC_INFO
static HD_RESULT network_dump_out_buf(NET_PATH_ID net_path, VENDOR_AI3_BUF *p_outbuf)
{
	HD_RESULT ret = HD_OK;

	const INT32 num_tokens_to_show = 10;  // 顯示前 3 個 token
	const INT32 top_k = 5;  // 每個 token 顯示 top-5
	const INT32 vocab_size = 151936;

	// === 關鍵：使用 SDK 提供的量化參數 ===
	const UINT32 fmt = p_outbuf->fmt;
	const UINT32 bits = HD_VIDEO_PXLFMT_BITS(fmt);
	const FLOAT scale_ratio = p_outbuf->scale_ratio;      // SDK 提供的 scale
	const INT32 zero_point = p_outbuf->zero_point;        // SDK 提供的 zero_point

	printf("=======================================\n");
	printf("LLM Output Format Info:\n");
	printf("  fmt=0x%x, bits=%u\n", fmt, bits);
	printf("  scale_ratio=%.6f, zero_point=%d\n", scale_ratio, zero_point);
	printf("  dims: w=%u h=%u c=%u batch=%u\n",
	       p_outbuf->width, p_outbuf->height, p_outbuf->channel, p_outbuf->batch_num);
	printf("=======================================\n");
	printf("LLM Output Logits (showing first %d tokens)\n", num_tokens_to_show);

	// === 使用 SDK 反量化公式：float = (fixed - zero_point) * scale ===

	for (int tok = 0; tok < num_tokens_to_show; tok++) {
		// 找出 top-k
		typedef struct {
			INT32 idx;
			FLOAT score;
		} ScorePair;

		ScorePair top_scores[5];
		for (int k = 0; k < top_k; k++) {
			top_scores[k].idx = -1;
			top_scores[k].score = -1e9;
		}

		for (int v = 0; v < vocab_size; v++) {
			FLOAT score;
			UINT32 offset = tok * vocab_size + v;

			// 根據格式讀取並使用 SDK 反量化公式
			if (bits == 16) {
				// uint16 fixed-point
				UINT16 *p_data = (UINT16 *)p_outbuf->va;
				INT32 fixed_val = (INT32)p_data[offset];
				// 反量化公式：float = (fixed - zero_point) * scale
				score = (FLOAT)(fixed_val - zero_point) * scale_ratio;
			} else if (bits == 8) {
				// int8/uint8 fixed-point
				UINT8 *p_data = (UINT8 *)p_outbuf->va;
				INT32 fixed_val = (INT32)p_data[offset];
				score = (FLOAT)(fixed_val - zero_point) * scale_ratio;
			} else if (bits == 32) {
				// float32 (不需反量化)
				FLOAT *p_data = (FLOAT *)p_outbuf->va;
				score = p_data[offset];
			} else {
				printf("Unsupported format bits: %u\n", bits);
				return HD_ERR_FAIL;
			}

			for (int k = 0; k < top_k; k++) {
				if (score > top_scores[k].score) {
					// 插入並下移
					for (int m = top_k - 1; m > k; m--) {
						top_scores[m] = top_scores[m - 1];
					}
					top_scores[k].idx = v;
					top_scores[k].score = score;
					break;
				}
			}
		}

		printf("Token[%d] Top-%d predictions:\n", tok, top_k);
		for (int k = 0; k < top_k; k++) {
			printf("  %d. vocab_id=%d, logit=%.4f\n",
			       k + 1, top_scores[k].idx, top_scores[k].score);
		}
	}

	printf("=======================================\n");

	return ret;
}

// 將 LLM 輸出寫入檔案 (用於後續 decoder)
static HD_RESULT save_llm_output_to_file(VENDOR_AI3_BUF *p_outbuf, const char *output_filename)
{
	HD_RESULT ret = HD_OK;
	FILE *fp = NULL;
	UINT32 write_size = 0;

	// LLM 輸出: [1, 320, 151936] float32
	const UINT32 expected_size = LLM_OUTPUT_BUF_SIZE;

	// 使用 AI3 返回的實際數據大小 (size_real)
	UINT32 actual_size = p_outbuf->size_real;

	// 如果 size_real 為 0，嘗試使用 size
	if (actual_size == 0) {
		actual_size = p_outbuf->size;
	}

	// 如果還是不對，根據維度計算實際大小
	if (actual_size == 0 || actual_size > expected_size) {
		actual_size = p_outbuf->width * p_outbuf->height * p_outbuf->channel *
		              p_outbuf->batch_num * (HD_VIDEO_PXLFMT_BITS(p_outbuf->fmt) / 8);
	}

	printf("Saving LLM output to file: %s\n", output_filename);
	printf("  Output shape: [%d, %d, %d]\n",
		LLM_OUTPUT_SHAPE_N, LLM_OUTPUT_SHAPE_T, LLM_OUTPUT_SHAPE_D);
	printf("  Expected size: %u bytes (%.2f MB)\n",
		expected_size, expected_size / (1024.0 * 1024.0));
	printf("  Buffer info: size=%u, size_real=%u, actual_size=%u\n",
		p_outbuf->size, p_outbuf->size_real, actual_size);
	printf("  Buffer dims: w=%u h=%u c=%u batch=%u fmt=0x%x\n",
		p_outbuf->width, p_outbuf->height, p_outbuf->channel,
		p_outbuf->batch_num, p_outbuf->fmt);
	printf("  Quantization params: scale_ratio=%.6f, zero_point=%d\n",
		p_outbuf->scale_ratio, p_outbuf->zero_point);

	fp = fopen(output_filename, "wb");
	if (!fp) {
		printf("Failed to open output file: %s\n", output_filename);
		return HD_ERR_FAIL;
	}

	// === 使用 SDK API 反量化並寫入 float32 格式 ===
	// 計算元素總數
	const UINT32 total_elements = p_outbuf->width * p_outbuf->height *
	                               p_outbuf->channel * p_outbuf->batch_num;
	const UINT32 bits = HD_VIDEO_PXLFMT_BITS(p_outbuf->fmt);
	const FLOAT scale_ratio = p_outbuf->scale_ratio;
	const INT32 zero_point = p_outbuf->zero_point;

	printf("  Dequantizing to float32 using SDK API...\n");
	printf("  - Total elements: %u\n", total_elements);
	printf("  - Input format: 0x%x (%u-bit), scale=%.6f, zero=%d\n",
	       p_outbuf->fmt, bits, scale_ratio, zero_point);

	// 分配 float32 緩衝區
	FLOAT *float_buffer = (FLOAT *)malloc(total_elements * sizeof(FLOAT));
	if (!float_buffer) {
		printf("Failed to allocate float buffer\n");
		fclose(fp);
		return HD_ERR_FAIL;
	}

	// 使用 SDK 官方 API 進行反量化
	// API 簽名: vendor_ai_cpu_util_fixed2float(in_data, in_fmt, out_data, scale_ratio, data_size, zero_point)
	ret = vendor_ai_cpu_util_fixed2float(
		(VOID *)p_outbuf->va,      // 輸入：量化數據
		p_outbuf->fmt,             // 輸入格式
		float_buffer,              // 輸出：float32 數據
		scale_ratio,               // scale ratio
		total_elements,            // 數據大小（元素數量）
		zero_point                 // zero point
	);

	if (ret != HD_OK) {
		printf("ERROR: vendor_ai_cpu_util_fixed2float failed (ret=0x%x)\n", ret);
		free(float_buffer);
		fclose(fp);
		return ret;
	}

	printf("  ✓ Dequantization completed successfully\n");

	write_size = fwrite(float_buffer, sizeof(FLOAT), total_elements, fp);

	if (write_size != total_elements) {
		printf("Write size mismatch: wrote %u elements, expected %u elements\n",
			write_size, total_elements);
		free(float_buffer);
		fclose(fp);
		return HD_ERR_FAIL;
	}

	free(float_buffer);
	fclose(fp);

	const UINT32 output_bytes = total_elements * sizeof(FLOAT);
	printf("Successfully saved dequantized LLM output:\n");
	printf("  - Format: float32\n");
	printf("  - Elements: %u\n", total_elements);
	printf("  - Size: %u bytes (%.2f MB)\n", output_bytes, output_bytes / (1024.0 * 1024.0));
	printf("  ✓ Ready for decoder (no dequantization needed)\n");

	return ret;
}

// 從 logits 中採樣下一個 token (greedy decoding)
static INT32 sample_next_token(VENDOR_AI3_BUF *p_outbuf, INT32 token_position)
{
	const INT32 vocab_size = 151936;
	const UINT32 fmt = p_outbuf->fmt;
	const UINT32 bits = HD_VIDEO_PXLFMT_BITS(fmt);
	const UINT32 sign = HD_VIDEO_PXLFMT_SIGN(fmt);
	// const UINT32 int_bits = HD_VIDEO_PXLFMT_INT(fmt);
	// const UINT32 frac_bits = HD_VIDEO_PXLFMT_FRAC(fmt);
	const FLOAT scale_ratio = p_outbuf->scale_ratio;
	const INT32 zero_point = p_outbuf->zero_point;

	INT32 best_token_id = 0;
	FLOAT best_score = -1e9;

	const INT32 seq_len = p_outbuf->channel;  // 320
	const INT32 vocab_size_actual = p_outbuf->height;  // 151936

	if (token_position >= seq_len) {
		printf("ERROR: token_position %d exceeds seq_len %d\n", token_position, seq_len);
		return -1;
	}

	// DEBUG: 印出 logits buffer 前 32 個原始值
	printf("\n[DEBUG] Raw logits buffer (token_position=0) 前 32 個值:\n");
	printf("  bits=%u, sign=%u, scale_ratio=%.6f, zero_point=%d\n", bits, sign, scale_ratio, zero_point);
	for (int v = 0; v < 32 && v < vocab_size_actual; v++) {
		UINT32 offset = v * seq_len + token_position;
		FLOAT score = 0.0f;

		if (bits == 16 && sign == 0) {
			UINT16 *p_data = (UINT16 *)p_outbuf->va;
			UINT16 raw_val = p_data[offset];
			score = (FLOAT)(raw_val - zero_point) * scale_ratio;
			printf("    v=%d, offset=%u, raw_uint16=%u, (raw-zp)*scale=%.6f\n", v, offset, raw_val, score);
		} else if (bits == 16 && sign == 1) {
			INT16 *p_data = (INT16 *)p_outbuf->va;
			INT16 raw_val = p_data[offset];
			score = (FLOAT)(raw_val - zero_point) * scale_ratio;
			printf("    v=%d, offset=%u, raw_int16=%d, (raw-zp)*scale=%.6f\n", v, offset, raw_val, score);
		}
	}
	printf("[DEBUG] End of raw buffer dump\n\n");

	for (INT32 v = 0; v < vocab_size && v < vocab_size_actual; v++) {
		FLOAT score = 0.0f;
		UINT32 offset = v * seq_len + token_position;

		if (bits == 16 && sign == 0) {
			UINT16 *p_data = (UINT16 *)p_outbuf->va;
			UINT16 fixed_val = p_data[offset];
			score = (FLOAT)(fixed_val - zero_point) * scale_ratio;
		} else if (bits == 16 && sign == 1) {
			INT16 *p_data = (INT16 *)p_outbuf->va;
			INT16 fixed_val = p_data[offset];
			score = (FLOAT)(fixed_val - zero_point) * scale_ratio;
		} else if (bits == 8) {
			UINT8 *p_data = (UINT8 *)p_outbuf->va;
			UINT8 fixed_val = p_data[offset];
			score = (FLOAT)(fixed_val - zero_point) * scale_ratio;
		} else if (bits == 32) {
			FLOAT *p_data = (FLOAT *)p_outbuf->va;
			score = p_data[offset];
		} else {
			printf("ERROR: Unsupported format bits: %u\n", bits);
			return -1;
		}

		if (score > best_score) {
			best_score = score;
			best_token_id = v;
		}
	}

	// 打印前 20 個 vocab 的 logit 值（用於診斷）
	if (token_position == 1) {
		printf("\nLogits for position %d (first 20 tokens):\n", token_position);
		for (INT32 v = 0; v < 20 && v < vocab_size; v++) {
			FLOAT score = 0.0f;
			UINT32 offset = v * seq_len + token_position;

			if (bits == 16 && sign == 0) {
				UINT16 *p_data = (UINT16 *)p_outbuf->va;
				UINT16 fixed_val = p_data[offset];
				score = (FLOAT)(fixed_val - zero_point) * scale_ratio;
			} else if (bits == 16 && sign == 1) {
				INT16 *p_data = (INT16 *)p_outbuf->va;
				INT16 fixed_val = p_data[offset];
				score = (FLOAT)(fixed_val - zero_point) * scale_ratio;
			} else if (bits == 8) {
				UINT8 *p_data = (UINT8 *)p_outbuf->va;
				UINT8 fixed_val = p_data[offset];
				score = (FLOAT)(fixed_val - zero_point) * scale_ratio;
			} else if (bits == 32) {
				FLOAT *p_data = (FLOAT *)p_outbuf->va;
				score = p_data[offset];
			} else {
				score = 0;
			}
			printf("  Token %3d: logit=%.4f\n", v, score);
		}
	}

	printf("  best_token_id=%d, best_score=%.4f\n", best_token_id, best_score);
	return best_token_id;
}

// 保存生成的 tokens 到檔案
static HD_RESULT save_generated_tokens(INT32 *tokens, INT32 num_tokens, const char *filename)
{
	FILE *fp = fopen(filename, "wb");
	if (!fp) {
		printf("ERROR: Failed to open %s for writing\n", filename);
		return HD_ERR_FAIL;
	}

	// 寫入 token 數量（作為 header）
	fwrite(&num_tokens, sizeof(INT32), 1, fp);

	// 寫入所有 tokens
	fwrite(tokens, sizeof(INT32), num_tokens, fp);

	fclose(fp);

	printf("\n");
	printf("=======================================\n");
	printf("Generated Tokens Summary:\n");
	printf("  - Total tokens: %d\n", num_tokens);
	printf("  - File: %s\n", filename);
	printf("  - File size: %zu bytes\n", sizeof(INT32) * (num_tokens + 1));
	printf("  - Format: int32 binary\n");
	printf("  - Structure: [count][token0][token1]...\n");
	printf("=======================================\n");

	return HD_OK;
}
#endif

// ===== Input 轉換函數 =====
// 將 float32[1, 1, 320, 1024] embeddings 轉換成 int8 fixed-point
static HD_RESULT convert_input_embeddings_to_fixed(void)
{
	// 假設 input_ids 已經以 float32 載入到 g_input_ids_mem
	// 需要轉換成 int8 fixed-point 格式（和模型期望的量化格式相同）

	printf("\n=== Converting float32 embeddings to int8 fixed-point ===\n");

	FLOAT *float_buf = (FLOAT *)g_input_ids_mem.va;  // 輸入：float32[1, 1, 320, 1024]
	INT32 total_elements = 1 * 1 * 320 * 1024;  // 327680

	// 【重要】使用模型期望的輸出格式來進行量化
	// 這需要先查詢模型期望的格式
	// 暫時使用 HD_VIDEO_PXLFMT_AI_SINT8（int8 fixed-point）
	HD_VIDEO_PXLFMT out_fmt = HD_VIDEO_PXLFMT_AI_SFIXED8(0);


	FLOAT in_scale_ratio = 1.0f;  // 輸入是浮點數，不需要縮放
	INT32 zero_point = 0;

	// 【關鍵】使用 SDK 提供的 vendor_ai_cpu_util_float2fixed 函數
	HD_RESULT ret = vendor_ai_cpu_util_float2fixed(
		float_buf,           // 輸入：float32 buffer
		in_scale_ratio,      // 輸入縮放係數
		float_buf,           // 輸出：直接覆蓋原始 buffer（因為 int8 比 float32 小）
		out_fmt,             // 輸出格式：int8 fixed-point
		total_elements,      // 元素數量
		zero_point           // zero-point
	);

	if (ret != HD_OK) {
		printf("ERROR: vendor_ai_cpu_util_float2fixed failed\n");
		return ret;
	}

	// Flush cache（因為修改了內存）
	hd_common_mem_flush_cache((VOID *)g_input_ids_mem.va, g_input_ids_mem.size);

	printf("✓ Conversion completed using vendor_ai_cpu_util_float2fixed\n");
	printf("  Elements: %d\n", total_elements);
	printf("  Output format: 0x%x (int8 fixed-point)\n", out_fmt);
	printf("  Size: %u bytes\n", total_elements);

	return HD_OK;
}

static HD_RESULT set_buf_by_out_path_list(NET_PATH_ID net_path)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + net_path;
	UINT32 proc_id = p_net->proc_id;
	UINT32 i;
	VENDOR_AI3_BUF ai_buf = {0};

	/* get out buf */
	for (i = 0; i < p_net->net_info.out_buf_cnt; i++) {
		// get out buf (by out path list)
		ret = vendor_ai3_net_get(proc_id, p_net->net_info.out_path_list[i], &ai_buf);
		if (HD_OK != ret) {
			printf("proc_id(%u) get out buf fail, i(%d), out_path(0x%lx)\n", proc_id, i, p_net->net_info.out_path_list[i]);
			goto exit;
		}
		if (ai_buf.size > p_net->out_mem[i].size) {
			printf("output size %u < ai_buf.size %u\r\n", p_net->out_mem[i].size, ai_buf.size);
			goto exit;
		}

		ai_buf.va = p_net->out_mem[i].va;
		ai_buf.pa = p_net->out_mem[i].pa;
		ai_buf.size = p_net->out_mem[i].size;

		ret = vendor_ai3_net_set(proc_id, p_net->net_info.out_path_list[i], &ai_buf);
		if (HD_OK != ret) {
			printf("proc_id(%u)set output buf fail !! (%lu)\n", proc_id, i);
			goto exit;
		}
	}

exit:
	return ret;
}

static HD_RESULT get_buf_by_out_path_list(NET_PATH_ID net_path)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + net_path;
	UINT32 proc_id = p_net->proc_id;
	UINT32 i;
	VENDOR_AI3_BUF ai_buf = {0};

	/* get out buf */
	for (i = 0; i < p_net->net_info.out_buf_cnt; i++) {
		printf("Processing output buffer %u/%u\n", i, p_net->net_info.out_buf_cnt);

		// get out buf (by out path list)
		ret = vendor_ai3_net_get(proc_id, p_net->net_info.out_path_list[i], &ai_buf);
		if (HD_OK != ret) {
			printf("net_path(%u), proc_id(%u) get out buf fail, i(%d), out_path(0x%lx)\n", net_path, proc_id, i,  p_net->net_info.out_path_list[i]);
			goto exit;
		}

		printf("Got output buffer %u: fmt=0x%x, va=0x%lx\n", i, ai_buf.fmt, ai_buf.va);

		// 【重要】根據文檔: DLA 寫入 DRAM 後,CPU 讀取前必須 flush cache
		if (hd_common_mem_flush_cache((VOID *)ai_buf.va, ai_buf.size) != HD_OK) {
			printf("flush cache failed for output buffer %u\r\n", i);
		}

		// Output 0: logits
		// Output 1~48: new kv-cache (需要更新到 past_key_values)
		if (i == 0) {
			printf("This is logits output (i==0)\n");
			// 這是 logits 輸出

			// 保存 logits buffer 供後續採樣使用（完整複製所有欄位）
			g_last_logits_buf.pa = ai_buf.pa;
			g_last_logits_buf.va = ai_buf.va;
			g_last_logits_buf.size = ai_buf.size;
			g_last_logits_buf.size_real = ai_buf.size_real;
			g_last_logits_buf.fmt = ai_buf.fmt;
			g_last_logits_buf.width = ai_buf.width;
			g_last_logits_buf.height = ai_buf.height;
			g_last_logits_buf.channel = ai_buf.channel;
			g_last_logits_buf.batch_num = ai_buf.batch_num;
			g_last_logits_buf.scale_ratio = ai_buf.scale_ratio;
			g_last_logits_buf.zero_point = ai_buf.zero_point;

			printf("Saved logits buffer: fmt=0x%x, bits=%u, va=0x%lx\n",
			       g_last_logits_buf.fmt,
			       HD_VIDEO_PXLFMT_BITS(g_last_logits_buf.fmt),
			       g_last_logits_buf.va);

#if DUMP_POSTPROC_INFO
			// dump out buf
			printf("dump_out_buf: path_id: 0x%lx\n", p_net->net_info.out_path_list[i]);
			ret = network_dump_out_buf(net_path, &ai_buf);
			if (HD_OK != ret) {
				printf("net_path(%u) dump out buf fail !!\n", net_path);
				goto exit;
			}

			// 保存完整 LLM 輸出到檔案（可選）
			char output_filename[256] = "llm_output.bin";

			// 註解掉檔案保存以節省磁碟空間
			ret = save_llm_output_to_file(&ai_buf, output_filename);
			if (HD_OK != ret) {
				printf("net_path(%u) save output to file fail !!\n", net_path);
			}
#endif
		} else {
			// Output 1~48: 更新 KV-cache
			// 【重要】模型輸出的 KV 是 concat 結果，包含 [prev_len + new_len]
			// 例如: 輸入 past_key [1,16,320,64] → 輸出 key [1,16,640,64]
			// 下次推論時，我們應該只使用最後 320 個位置（丟棄最早的以維持長度）

			int kv_idx = i - 1;  // 0-based kv index
			int layer_idx = kv_idx / 2;
			int is_value = kv_idx % 2;  // 0=K, 1=V

			if (layer_idx < LLM_NUM_LAYERS) {
				MEM_PARM *target = is_value ? &g_kv_cache[layer_idx].v_mem : &g_kv_cache[layer_idx].k_mem;

				// 診斷輸出 KV 的實際格式
				if (i == 1) {  // 只在第一個 KV 輸出時列印
					printf("\n=== KV-Cache Output Format Diagnostic ===\n");
					printf("KV-Cache output[%d] (layer 0, key):\n", i);
					printf("  fmt=0x%x, bits=%u\n", ai_buf.fmt, HD_VIDEO_PXLFMT_BITS(ai_buf.fmt));
					printf("  width=%u, height=%u, channel=%u, batch=%u\n",
					       ai_buf.width, ai_buf.height, ai_buf.channel, ai_buf.batch_num);
					printf("  size=%u bytes\n", ai_buf.size);
					printf("  Expected input KV: size=%u\n", target->size);
				}

				// 簡單方案：複製輸出的 KV 到輸入緩衝

				// 輸出格式可能不同（int16 K, int8 V），但尺寸應該匹配
				// 如果輸出小於目標，就直接複製；如果更大，只複製需要的部分
				if (ai_buf.size <= target->size) {
					// 輸出小於等於目標，直接複製
					memcpy((void *)target->va, (void *)ai_buf.va, ai_buf.size);
					// 清空剩餘部分（如果有的話）
					if (ai_buf.size < target->size) {
						memset((UINT8 *)target->va + ai_buf.size, 0, target->size - ai_buf.size);
					}
					hd_common_mem_flush_cache((void *)target->va, target->size);
					printf("Updated KV-cache layer %d %s (copied %u bytes)\n",
					       layer_idx, is_value ? "V" : "K", ai_buf.size);
				} else {
					// 輸出大於目標，只複製前 target->size 字節
					memcpy((void *)target->va, (void *)ai_buf.va, target->size);
					hd_common_mem_flush_cache((void *)target->va, target->size);
					printf("Updated KV-cache layer %d %s (copied %u bytes, truncated from %u)\n",
					       layer_idx, is_value ? "V" : "K", target->size, ai_buf.size);
				}
			}
		}
	}

exit:
	return ret;
}

static HD_RESULT set_buf_by_in_path_list(VIDEO_LIVEVIEW *p_stream)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + p_stream->net_path;
	UINT32 proc_id = p_net->proc_id;
	UINT32 i;
	VENDOR_AI3_BUF ai_buf[LLM_TOTAL_INPUTS] = {0}; // 51 個輸入

	// 【關鍵修正】先向模型查詢期望的輸入規格，然後設定 buffers
	ret = setup_llm_ai3_inputs(ai_buf, proc_id, &p_net->net_info, p_net->net_info.in_path_list);
	if (ret != HD_OK) {
		printf("setup_llm_ai3_inputs failed, ret=%d\n", ret);
		return ret;
	}

	// 【重要】根據文檔: 在 CPU 寫入輸入數據後,必須 flush cache
	// Flush input_ids
	if (hd_common_mem_flush_cache((VOID *)g_input_ids_mem.va, g_input_ids_mem.size) != HD_OK) {
		printf("flush cache failed for input_ids\r\n");
	}

	// Flush attention_mask
	if (hd_common_mem_flush_cache((VOID *)g_attention_mask_mem.va, g_attention_mask_mem.size) != HD_OK) {
		printf("flush cache failed for attention_mask\r\n");
	}

	// Flush position_ids
	if (hd_common_mem_flush_cache((VOID *)g_position_ids_mem.va, g_position_ids_mem.size) != HD_OK) {
		printf("flush cache failed for position_ids\r\n");
	}

	// Flush all KV-Cache buffers
	for (i = 0; i < LLM_NUM_LAYERS; i++) {
		if (hd_common_mem_flush_cache((VOID *)g_kv_cache[i].k_mem.va, g_kv_cache[i].k_mem.size) != HD_OK) {
			printf("flush cache failed for kv_cache[%u].k\r\n", i);
		}
		if (hd_common_mem_flush_cache((VOID *)g_kv_cache[i].v_mem.va, g_kv_cache[i].v_mem.size) != HD_OK) {
			printf("flush cache failed for kv_cache[%u].v\r\n", i);
		}
	}

	// 【關鍵】根據文檔: "每次在呼叫 proc() 前,使用者必須完整設定全部輸入緩衝區"
	// 設定到 AI3 network (共 51 個輸入: 3 [input_ids, attention_mask, position_ids] + 48 kv-cache)
	if (p_net->net_info.in_buf_cnt != LLM_TOTAL_INPUTS) {
		printf("Warning: Expected %d inputs, but model has %u inputs\n",
			LLM_TOTAL_INPUTS, p_net->net_info.in_buf_cnt);
	}

	for (i = 0; i < p_net->net_info.in_buf_cnt; i++) {
		ret = vendor_ai3_net_set(proc_id, p_net->net_info.in_path_list[i], &ai_buf[i]);
		if (HD_OK != ret) {
			printf("proc_id(%u) set input[%u] fail !!\n", proc_id, i);
			goto exit;
		}
	}

	printf("Set %u LLM input buffers successfully (with cache sync)\n", p_net->net_info.in_buf_cnt);

exit:
	return ret;
}

static HD_RESULT allocate_buf_by_out_path_list(NET_PATH_ID net_path)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + net_path;
	UINT32 proc_id = p_net->proc_id;
	UINT32 i;
	VENDOR_AI3_BUF ai_buf = {0};
	CHAR mem_name[23];

	/* get out path list */
	p_net->out_mem = (MEM_PARM *)malloc(sizeof(MEM_PARM) * p_net->net_info.out_buf_cnt);
	memset(p_net->out_mem, 0, sizeof(MEM_PARM) * p_net->net_info.out_buf_cnt);

	/* get out buf */
	for (i = 0; i < p_net->net_info.out_buf_cnt; i++) {
		// get out buf (by out path list)
		ret = vendor_ai3_net_get(proc_id, p_net->net_info.out_path_list[i], &ai_buf);
		if (HD_OK != ret) {
			printf("proc_id(%u) get out buf fail, i(%d), out_path(0x%lx)\n", proc_id, i, p_net->net_info.out_path_list[i]);
			goto exit;
		}

		// // allocate in buf
		snprintf(mem_name, 23, "output_buf %u", i);
		ret = mem_alloc(&p_net->out_mem[i], mem_name,  ai_buf.size);
		if (ret != HD_OK) {
			printf("proc_id(%lu) alloc ai_in_buf fail\r\n", proc_id);
			goto exit;
		}

		printf("alloc_outbuf: pa = 0x%lx, va = 0x%lx, size = %u\n", p_net->out_mem[i].pa, p_net->out_mem[i].va, p_net->out_mem[i].size);
	}
	return ret;
exit:
	for (i = 0; i < p_net->net_info.out_buf_cnt; i++) {
		if(p_net->out_mem && p_net->out_mem[i].va) {
			mem_free(&p_net->out_mem[i]);
		}
	}
	if (p_net->out_mem) {
		free(p_net->out_mem);
	}

	return ret;
}

#if (DBG_PERF_TIME_UT || DBG_PERF_TIME_UT2)
static HD_RESULT perf_begin(void)
{
	vendor_ai3_dev_perf_begin(VENDOR_AI3_PERF_ID_TIME_UT);
	return HD_OK;
}

static HD_RESULT perf_end(void)
{
	UINT32 i;
	VENDOR_AI3_PERF_TIME_UT perf_time_ut = {0};
	vendor_ai3_dev_perf_end(VENDOR_AI3_PERF_ID_TIME_UT, &perf_time_ut);
#if DBG_PERF_TIME_UT
	printf("\r\n ************* util-per-proc() *************\r\n");
#endif
#if DBG_PERF_TIME_UT2
	printf("\r\n ************* util-per-second *************\r\n");
#endif
	for (i=0; i<perf_time_ut.core_count; i++) {
	    printf("%8s: time(us) = %7d, util(%%) = %6.2f\r\n",
	    perf_time_ut.core[i].name, perf_time_ut.core[i].time, ((float)perf_time_ut.core[i].util)/100);
	}
	printf("\r\n");
	return HD_OK;
}
#endif

static HD_RESULT network_user_start(VIDEO_LIVEVIEW *p_stream)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + p_stream->net_path;
	UINT32 proc_id = p_net->proc_id;

	p_stream->proc_start = 0;
	p_stream->proc_exit = 0;
	p_stream->proc_oneshot = 0;
	p_stream->proc_oneshot_done = 0;  // 初始化完成標誌

	ret = vendor_ai3_net_start(proc_id);
	if (HD_OK != ret) {
		printf("net_path(%u), proc_id(%u) vendor_ai3_net_start fail !!\n", p_stream->net_path, proc_id);
	}

	ret = pthread_create(&p_stream->proc_thread_id, NULL, network_user_thread, (VOID *)(p_stream));
	if (ret < 0) {
		return HD_ERR_FAIL;
	}

	p_stream->proc_start = 1;
	p_stream->proc_exit = 0;
	p_stream->proc_oneshot = 0;
	p_stream->proc_oneshot_done = 0;  // 初始化完成標誌

	return ret;
}

static HD_RESULT network_user_oneshot(VIDEO_LIVEVIEW *p_stream)
{
	HD_RESULT ret = HD_OK;
	p_stream->proc_oneshot = 1;
	p_stream->proc_oneshot_done = 0;  // 重置完成標誌
	return ret;
}

static HD_RESULT network_user_stop(VIDEO_LIVEVIEW *p_stream)
{
	HD_RESULT ret = HD_OK;
	NET_PROC *p_net = g_net + p_stream->net_path;
	UINT32 proc_id = p_net->proc_id;

	p_stream->proc_exit = 1;

	if (p_stream->proc_thread_id) {
		pthread_join(p_stream->proc_thread_id, NULL);
	}

	//stop: should be call after last time proc
	ret = vendor_ai3_net_stop(proc_id);
	if (HD_OK != ret) {
		printf("net_path(%u), proc_id(%u) vendor_ai3_net_stop fail !!\n", p_stream->net_path, proc_id);
	}
	return ret;
}

static VOID *network_user_thread(VOID *arg)
{
	HD_RESULT ret = HD_OK;

	VIDEO_LIVEVIEW *p_stream = (VIDEO_LIVEVIEW *)arg;
	NET_PROC *p_net = g_net + p_stream->net_path;
	UINT32 proc_id = p_net->proc_id;
    UINT32 job_priority = VENDOR_AI_JOB_PRI(0);
    UINT32 core_mask = VENDOR_AI_CORE_MASK_DEFAULT;

	printf("\r\n");
	while (p_stream->proc_start == 0) {
		sleep(1);
	}

	printf("\r\n");
	while (p_stream->proc_exit == 0) {

		if (p_stream->proc_oneshot) {

#if (FREE_RUN==0)
			p_stream->proc_oneshot = 0;
#endif

			ret = set_buf_by_in_path_list(p_stream);
			if (HD_OK != ret) {
				printf("net_path(%u) get in_buf fail(%d) !!\n", p_stream->net_path, ret);
				goto skip;
			}

#if (FREE_RUN==0)
			printf("net_path(%u), proc_id(%u) oneshot ...\n", p_stream->net_path, proc_id);
#endif

			ret = set_buf_by_out_path_list(p_stream->net_path);
			if (HD_OK != ret) {
				printf("net_path(%u), proc_id(%u) set in_buf fail(%d) !!\n", p_stream->net_path, proc_id, ret);
				goto skip;
			}

            vendor_ai3_net_set(proc_id, VENDOR_AI3_NET_PARAM_JOB_PRI, &job_priority);

            vendor_ai3_net_set(proc_id, VENDOR_AI3_NET_PARAM_CORE_MASK, &core_mask);

#if DBG_PERF_TIME_UT
			perf_begin();
#endif
			// do net proc
			ret = vendor_ai3_net_proc(proc_id);
			if (HD_OK != ret) {
				printf("net_path(%u), proc_id(%u) proc fail !!\n", p_stream->net_path, proc_id);
				goto skip;
			}
#if DBG_PERF_TIME_UT
			perf_end();
#endif
#if (FREE_RUN==0)
			printf("net_path(%u), proc_id(%u) oneshot done!\n", p_stream->net_path, proc_id);
#endif

			// get buf by out_path_list
			ret = get_buf_by_out_path_list(p_stream->net_path);
			if (HD_OK != ret) {
				printf("net_path(%u) get out_buf fail(%d) !!\n", p_stream->net_path, ret);
				goto skip;
			}

			// 標記推論真正完成（在 buffer 取得之後）
			p_stream->proc_oneshot_done = 1;
		}
		usleep(20);
	}
skip:

	return 0;
}


#if DBG_PERF_TIME_UT2
typedef struct _PERF_MONITOR {

	pthread_t  proc_thread_id;
	UINT32 proc_start;
	UINT32 proc_exit;
} PERF_MONITOR;

static VOID *network_monitor_thread(VOID *arg)
{
	PERF_MONITOR *p_stream = (PERF_MONITOR *)arg;

	printf("\r\n");
	while (p_stream->proc_start == 0) {
		sleep(1);
	}

	printf("\r\n");
	while (p_stream->proc_exit == 0) {

		perf_begin();
		sleep(1); //sleep 1s
		perf_end();
		//usleep(100);
	}

	return 0;
}

static HD_RESULT network_monitor_start(PERF_MONITOR *p_stream)
{
	HD_RESULT ret = HD_OK;

	p_stream->proc_start = 0;
	p_stream->proc_exit = 0;

	ret = pthread_create(&p_stream->proc_thread_id, NULL, network_monitor_thread, (VOID *)(p_stream));
	if (ret < 0) {
		return HD_ERR_FAIL;
	}

	p_stream->proc_start = 1;
	p_stream->proc_exit = 0;

	return ret;
}

static HD_RESULT network_monitor_stop(PERF_MONITOR *p_stream)
{
	HD_RESULT ret = HD_OK;

	p_stream->proc_exit = 1;

	if (p_stream->proc_thread_id) {
		pthread_join(p_stream->proc_thread_id, NULL);
	}

	return ret;
}
#endif

/*-----------------------------------------------------------------------------*/
/* Interface Functions                                                         */
/*-----------------------------------------------------------------------------*/
/*
 * LLM 推論範例 - 使用 AI3 SDK
 *
 * 根據 NotebookLM 文檔重點:
 * 1. LLM 是多輸入網路 (Multi-Blob): 需要 input_ids 和 past_key_values
 * 2. 輸入格式: 特徵數據 (FMT_FEAT),使用定點格式在 DLA 上運算
 * 3. KV-Cache 管理: 在應用程式層實作,需手動處理輸入/輸出迴傳
 * 4. Cache Sync: CPU 寫入前必須 flush,DLA 寫入後 CPU 讀取前必須 flush
 * 5. 完整設定: 每次 proc() 前必須設定"所有"輸入緩衝區
 *
 * 本範例示範:
 * - 載入 input_ids 從 binary 檔案
 * - 初始化 24 層 KV-Cache (零初始化)
 * - 設定 49 個輸入 buffers (1 input_ids + 48 kv-cache)
 * - 執行推論並取得輸出 logits
 * - 正確的 cache sync 操作
 */
int main(int argc, char *argv[])
{
	if (argc != 4) {
		printf("usage: %s <input_ids.bin> <attention_mask.bin> <position_ids.bin>\n", argv[0]);
		printf("\n");
		printf("Input Files (Binary Format):\n");
		printf("  1. input_ids.bin:       [1, 320, 1024] - quantized format (check model spec)\n");
		printf("     - Size: depends on quantization (int8/int16/float32)\n");
		printf("\n");
		printf("  2. attention_mask.bin:  [1, 16, 320, 640] - float32\n");
		printf("     - Size: 1 × 16 × 320 × 640 × 4 = 13,107,200 bytes (~12.5 MB)\n");
		printf("     - Format: IEEE 754 float32 binary\n");
		printf("     - Values: 1.0 = attend, 0.0 = mask\n");
		printf("\n");
		printf("  3. position_ids.bin:    [1, 320] - int32\n");
		printf("     - Size: 1 × 320 × 4 = 1,280 bytes\n");
		printf("     - Format: signed 32-bit integer binary\n");
		printf("     - Values: 1 = padding, non-1 = actual position index\n");
		printf("\n");
		printf("Model I/O Summary:\n");
		printf("  Inputs (51 total):\n");
		printf("    0. input_ids:       [1, 320, 1024]    (quantized, from file)\n");
		printf("    1. attention_mask:  [1, 16, 320, 640] (float32, from file)\n");
		printf("    2. position_ids:    [1, 320]          (int32, from file)\n");
		printf("    3-50. past_kv:      24 layers × 2 (K,V) [1,16,320,64] (zero-init)\n");
		printf("  Outputs (49 total):\n");
		printf("    0. logits:          [1, 320, 151936]  float32\n");
		printf("    1-48. new_kv:       24 layers × 2 (K,V) [1,16,320,64] float32\n");
		printf("\n");
		printf("  Output will be saved to: llm_output_YYYYMMDD_HHMMSS_N.bin\n");
		printf("    - Format: float32 binary\n");
		printf("    - Size: ~185 MB per file\n");
		return -1;
	}

	VIDEO_LIVEVIEW stream[1] = {0}; //0: net proc
#if DBG_PERF_TIME_UT2
	PERF_MONITOR mon[1] = {0};
#endif
	HD_COMMON_MEM_INIT_CONFIG mem_cfg = {0};
	HD_RESULT ret;
	INT key;

	//net_in - LLM 配置
	NET_IN_CONFIG in_cfg = {
		.embedding_weight_filename = "para/embedding_weight.bin",
	};
	snprintf(in_cfg.input_filename, sizeof(in_cfg.input_filename), "%s", argv[1]);
	snprintf(in_cfg.attention_mask_filename, sizeof(in_cfg.attention_mask_filename), "%s", argv[2]);
	snprintf(in_cfg.position_ids_filename, sizeof(in_cfg.position_ids_filename), "%s", argv[3]);
	// snprintf(in_cfg.embedding_weight_filename, sizeof(in_cfg.embedding_weight_filename), "para/embedding_weight.bin");

	//net proc - LLM 模型
	NET_PROC_CONFIG net_cfg = {
		.model_filename = "para/nvt_model.bin",
	};

	printf("\r\n=== LLM Inference Sample ===\r\n");
	printf("Input files:\n");
	printf("  - input_ids:      %s\n", in_cfg.input_filename);
	printf("  - attention_mask: %s\n", in_cfg.attention_mask_filename);
	printf("  - position_ids:   %s\n", in_cfg.position_ids_filename);
	printf("Model file: %s\n", net_cfg.model_filename);
	printf("\r\n");

	stream[0].in_path = 0;
	stream[0].net_path = 0;

	// init hdal
	ret = hd_common_init(0);
	if (ret != HD_OK) {
		printf("hd_common_init fail=%d\n", ret);
		goto exit;
	}

	// init mem
	{
		// config common pool
		network_mem_config(stream[0].net_path, &mem_cfg, &net_cfg);
	}
#if defined(_BSP_NS02201_)
	ret = hd_common_mem_init(&mem_cfg);
	if (HD_OK != ret) {
		printf("hd_common_mem_init err: %d\r\n", ret);
		goto exit;
	}
#endif

	// init all modules
	ret = init_module();
	if (ret != HD_OK) {
		printf("init fail=%d\n", ret);
		goto exit;
	}

	// set open config
	ret = input_set_config(stream[0].in_path, &in_cfg);
	if (HD_OK != ret) {
		printf("in_path(%u) input_set_config fail=%d\n", stream[0].in_path, ret);
		goto exit;
	}
	ret = network_set_config(stream[0].net_path, &net_cfg);
	if (HD_OK != ret) {
		printf("net_path(%u) network_set_config fail=%d\n", stream[0].net_path, ret);
		goto exit;
	}

	// open video_liveview modules
	ret = open_module(&stream[0]);
	if (ret != HD_OK) {
		printf("open fail=%d\n", ret);
		goto exit;
	}

	// start
	input_start(stream[0].in_path);
	network_user_start(&stream[0]);
	allocate_buf_by_out_path_list(stream[0].net_path);

#if DBG_PERF_TIME_UT2
	network_monitor_start(&mon[0]);
#endif
	printf("=== LLM Inference Control ===\n");
	printf("Commands:\n");
	printf("  q - Quit\n");
	printf("  r - Run LLM inference once\n");
	printf("  g - Generate tokens (auto-regressive loop)\n");
	printf("==============================\n");

	do {
		key = getchar();
		if (key == 'r') {
			// run once
			printf("\n=== Running LLM inference (single shot) ===\n");
			network_user_oneshot(&stream[0]);
			continue;
		}

		if (key == 'g') {
			// 自回歸生成循環
			const INT32 max_new_tokens = 20;
			printf("\n=== Starting Auto-regressive Generation ===\n");
			printf("Generating %d new tokens...\n", max_new_tokens);

			// 重置生成計數器
			g_num_generated = 0;
			memset(g_generated_tokens, 0, sizeof(g_generated_tokens));

		for (INT32 step = 0; step < max_new_tokens; step++) {
			printf("\n--- Generation Step %d/%d ---\n", step + 1, max_new_tokens);

			// === 同步執行推論（主線程） ===
			NET_PROC *p_net = g_net + 0;  // net_path = 0
			UINT32 proc_id = p_net->proc_id;
			HD_RESULT ret_proc = HD_OK;

			printf("Setting input buffers...\n");
			ret_proc = set_buf_by_in_path_list(&stream[0]);
			if (ret_proc != HD_OK) {
				printf("✗ Failed to set input buffers: %d\n", ret_proc);
				break;
			}

			printf("Setting output buffers...\n");
			ret_proc = set_buf_by_out_path_list(0);  // net_path = 0
			if (ret_proc != HD_OK) {
				printf("✗ Failed to set output buffers: %d\n", ret_proc);
				break;
			}

			printf("Running inference...\n");
			ret_proc = vendor_ai3_net_proc(proc_id);
			if (ret_proc != HD_OK) {
				printf("✗ Inference failed: %d\n", ret_proc);
				break;
			}

			printf("Getting output buffers...\n");
			ret_proc = get_buf_by_out_path_list(0);  // net_path = 0
			if (ret_proc != HD_OK) {
				printf("✗ Failed to get output buffers: %d\n", ret_proc);
				break;
			}

			printf("✓ Inference completed\n");
				// 從輸出中採樣 next token
				// 採樣位置：從當前步驟的位置採樣（step 是 0-indexed）
				// 初始輸入有 1 個有效位置，所以我們從位置 step+1 採樣
				INT32 sample_position = step + 1;
				INT32 new_token = sample_next_token(&g_last_logits_buf, sample_position);

				if (new_token >= 0) {
					g_generated_tokens[g_num_generated++] = new_token;
					printf("✓ Sampled token[%d]: %d (from position %d)\n", g_num_generated - 1, new_token, sample_position);

					// === 集成 embedding 查詢和更新 ===
					// 1. 從嵌入權重矩陣中查詢該 token 的嵌入向量
					FLOAT temp_embedding[1024];
					HD_RESULT ret = get_embedding_vector(new_token, temp_embedding, 1024);
					if (ret != HD_OK) {
						printf("✗ Failed to get embedding vector for token %d\n", new_token);
						break;
					}
					printf("  ✓ Retrieved embedding vector for token %d\n", new_token);

					// 2. 轉換 float32 嵌入向量為 int8 fixed-point
					// 使用 SDK API 進行量化
					ret = vendor_ai_cpu_util_float2fixed(
						temp_embedding,                   // input: float32 embedding [1024]
						1.0f,                             // scale (no scaling)
						temp_embedding,                   // output: overwrites input buffer
						HD_VIDEO_PXLFMT_AI_SINT8,        // output format
						1024,                             // num_elements
						0                                 // zero_point
					);
					if (ret != HD_OK) {
						printf("✗ Failed to quantize embedding vector\n");
						break;
					}
					printf("  ✓ Quantized embedding to int8 fixed-point\n");

					// 3. 更新 input_ids 緩衝區
					// input_ids 形狀：[1, 1, 320, 1024] int8 fixed-point
					// 為簡化起見，將新嵌入附加到位置 [0, 0, step+1, :]
					// 假設前 step 個位置已填充，現在填充位置 step+1
					INT32 update_position = step + 1;
					if (update_position < 320) {
						INT8 *input_ids_int8 = (INT8 *)g_input_ids_mem.va;
						INT32 offset = update_position * 1024;  // [1,1,pos,0]

						// 複製量化後的嵌入向量到 input_ids 緩衝區
						memcpy(&input_ids_int8[offset], temp_embedding, 1024 * sizeof(INT8));
						printf("  ✓ Updated input_ids at position [0, 0, %d, :]\n", update_position);

						// 4. attention_mask 已經預先設置為 [1, 16, 320, 640]（全 1），無需修改
						// 它表示：query_len=320, key_len=640（past+current）
						// 在自迴歸中，KV 序列長度會逐漸增長，但 mask 始終允許 query 看到所有 KV

						// 5. 更新 position_ids
						// position_ids 形狀：[1, 320] int32
						// 新位置的 position_id = step+1（對應實際序列位置）
						INT32 *position_ids = (INT32 *)g_position_ids_mem.va;
						position_ids[update_position] = update_position;
						printf("  ✓ Updated position_ids at position %d to %d\n", update_position, update_position);

						// 清空 CPU 快取，確保 DLA 看到最新數據
						hd_common_mem_flush_cache((VOID *)g_input_ids_mem.va, g_input_ids_mem.size);
						hd_common_mem_flush_cache((VOID *)g_position_ids_mem.va, g_position_ids_mem.size);
						// attention_mask 無需 flush，因為沒有修改
					} else {
						printf("✗ Update position %d exceeds input_ids capacity (320)\n", update_position);
						break;
					}
				} else {
					printf("✗ Failed to sample token at step %d\n", step + 1);
					break;
				}

				// KV-cache 已在 get_buf_by_out_path_list 中自動更新

				printf("Step %d completed\n", step + 1);
			}

			// 保存生成的 tokens
			if (g_num_generated > 0) {
				char token_filename[256];
				time_t now = time(NULL);
				struct tm *t = localtime(&now);

				snprintf(token_filename, sizeof(token_filename),
					"generated_tokens_%04d%02d%02d_%02d%02d%02d.bin",
					t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
					t->tm_hour, t->tm_min, t->tm_sec);

				ret = save_generated_tokens(g_generated_tokens, g_num_generated, token_filename);
				if (HD_OK == ret) {
					printf("\n✓ Successfully saved %d tokens to %s\n", g_num_generated, token_filename);
				} else {
					printf("\n✗ Failed to save generated tokens\n");
				}
			}

			printf("\n=== Generation Complete ===\n");
			continue;
		}

		if (key == 'q' || key == 0x3) {
			break;
		}
	} while (1);
#if DBG_PERF_TIME_UT2
	network_monitor_stop(&mon[0]);
#endif
	// stop
	input_stop(stream[0].in_path);
	network_user_stop(&stream[0]);

exit:

	// close video_liveview modules
	ret = close_module(&stream[0]);
	if (ret != HD_OK) {
		printf("close fail=%d\n", ret);
	}

	// uninit all modules
	ret = exit_module();
	if (ret != HD_OK) {
		printf("exit fail=%d\n", ret);
	}

#if defined(_BSP_NS02201_)
	// uninit memory
	ret = hd_common_mem_uninit();
	if (ret != HD_OK) {
		printf("mem fail=%d\n", ret);
	}
#endif
	// uninit hdal
	ret = hd_common_uninit();
	if (ret != HD_OK) {
		printf("common fail=%d\n", ret);
	}

	return ret;
}
