import numpy as np
import sounddevice as sd
import torch
from df.enhance import init_df
from df.utils import as_complex, as_real, get_norm_alpha
from libdf import DF, erb, erb_norm, unit_norm

# ==========================================
# 1. KHỞI TẠO MÔ HÌNH VÀ THAM SỐ ÂM THANH
# ==========================================
print("🔄 Đang khởi tạo mô hình DeepFilterNet3...")
model, df_state, _ = init_df()
model.eval()

# Tần số mẫu chuẩn 48kHz
SAMPLE_RATE = 48000
HOP_SIZE = df_state.hop_size()  # 480 mẫu = 10ms

# Đặt CHUNK_SIZE = 1920 mẫu (~40ms) để CPU xử lý ổn định, không bị overflow/underflow
CHUNK_SIZE = HOP_SIZE * 4  # 40ms

# Reset trạng thái ẩn của mô hình lần đầu tiên
if hasattr(model, "reset_h0"):
    model.reset_h0(batch_size=1, device="cpu")

# Số lượng bin tần số Deep Filtering
nb_df = getattr(model, "nb_df", getattr(model, "df_bins", 96))
erb_fb = df_state.erb_widths()
norm_alpha = get_norm_alpha(False)

print(f"✅ Thiết lập: {SAMPLE_RATE}Hz | Buffer: {CHUNK_SIZE} mẫu ({CHUNK_SIZE / SAMPLE_RATE * 1000:.1f}ms)")
print("=" * 60)
print("🎙️ MIC ĐÃ SẴN SÀNG! ĐEO TAI NGHE VÀ NÓI THỬ VÀO MICROPHONE.")
print("   (Thử gõ phím, bật quạt gió để kiểm tra khả năng lọc ồn)")
print("   Nhấn Ctrl + C để dừng.")
print("=" * 60)

# ==========================================
# 2. HÀM STREAMING KHÔNG RESET BỘ NHỚ
# ==========================================
def stream_process(audio_np):
    """
    Xử lý âm thanh dạng Stream liên tục, duy trì bộ nhớ (reset=False)
    """
    # 1. Biến đổi STFT liên tục từ miền thời gian sang tần số
    spec = df_state.analysis(audio_np, reset=False)  # Shape: [1, Tf, F]
    
    # 2. Trích xuất đặc trưng ERB và Phổ phức
    erb_feat = torch.as_tensor(erb_norm(erb(spec, erb_fb), norm_alpha)).unsqueeze(1)
    spec_feat = as_real(torch.as_tensor(unit_norm(spec[..., :nb_df], norm_alpha)).unsqueeze(1))
    spec_real = as_real(torch.as_tensor(spec).unsqueeze(1))
    
    # 3. Cho qua mạng nơ-ron AI (Mô hình tự động cập nhật GRU state)
    with torch.no_grad():
        enhanced = model(spec_real, erb_feat, spec_feat)[0]
    
    # 4. Biến đổi ngược ISTFT liên tục về sóng âm sạch
    enhanced_c = as_complex(enhanced.squeeze(1))
    out_audio = df_state.synthesis(enhanced_c.numpy(), reset=False)
    return out_audio


# ==========================================
# 3. HÀM CALLBACK PHẦN CỨNG ÂM THANH
# ==========================================
def audio_callback(indata, outdata, frames, time_info, status):
    # Lấy dữ liệu mic dạng mảng 2D: [1, frames]
    input_chunk = indata[:, 0].reshape(1, -1).astype(np.float32)
    
    # Chạy lọc qua AI
    clean_chunk = stream_process(input_chunk)
    
    # Gán vào outdata để phát ra tai nghe ngay lập tức
    clean_1d = clean_chunk.squeeze(0)
    outdata[:, 0] = clean_1d[:frames]


# ==========================================
# 4. BẬT LUỒNG ÂM THANH
# ==========================================
with sd.Stream(
    samplerate=SAMPLE_RATE,
    blocksize=CHUNK_SIZE,
    channels=1,
    dtype="float32",
    callback=audio_callback,
    latency="low",
):
    try:
        while True:
            sd.sleep(1000)
    except KeyboardInterrupt:
        print("\n🛑 Đã dừng Microphone.")