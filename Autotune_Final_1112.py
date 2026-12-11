import queue
import threading
import time
from pathlib import Path
import numpy as np
import sounddevice as sd
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import mlab
from scipy.signal import butter, sosfilt, sosfilt_zi, firwin, lfilter, lfilter_zi
FS = 48000
CHANNELS = 1
BLOCK_SIZE = 2048
CLIP_LEVEL = 0.99
QUEUE_BLOCKS = 24
ORIGINAL_LIVE_FILENAME = 'original_live.wav'
PROCESSED_LIVE_FILENAME = 'processed_live.wav'
LIVE_COMPARISON_FILENAME = 'live_comparison.png'
SCALE_SEMITONES = list(range(12))
PITCH_CORRECTION_STRENGTH = 0.85
PITCH_MIN_HZ = 80.0
PITCH_MAX_HZ = 1000.0
PHASE_MATCH_ENABLED = True
PHASE_OVERLAP = 256
PHASE_SEARCH = int(FS / PITCH_MIN_HZ / 2)
PHASE_MIN_CORR = 0.2


def _make_highpass(cutoff=80.0, fs=FS, order=4):
    sos = butter(order, cutoff / (fs / 2), btype='high', output='sos')
    return sos


def _make_lowpass(cutoff=8000.0, fs=FS, order=4):
    sos = butter(order, cutoff / (fs / 2), btype='low', output='sos')
    return sos


def _make_preemphasis(cutoff=3000.0, fs=FS):
    alpha = 1.0 - 2.0 * np.pi * cutoff / fs
    alpha = float(np.clip(alpha, 0.0, 1.0))
    b = np.array([1.0, -alpha], dtype=np.float64)
    a = np.array([1.0], dtype=np.float64)
    return (b, a)


class FilterBank:

    def __init__(self, fs=FS):
        self.fs = fs
        self._hp_sos = _make_highpass(80.0, fs)
        self._lp_sos = _make_lowpass(8000.0, fs)
        self._pe_b, self._pe_a = _make_preemphasis(3000.0, fs)
        self._hp_zi = sosfilt_zi(self._hp_sos)
        self._lp_zi = sosfilt_zi(self._lp_sos)
        n_pe = max(len(self._pe_b), len(self._pe_a)) - 1
        self._pe_zi = np.zeros(n_pe, dtype=np.float64)

    def apply_preemphasis(self, x: np.ndarray) -> np.ndarray:
        x64 = x.astype(np.float64)
        y, self._pe_zi = lfilter(self._pe_b, self._pe_a, x64, zi=self._pe_zi)
        return y.astype(np.float32)

    def apply_output_filters(self, x: np.ndarray) -> np.ndarray:
        x64 = x.astype(np.float64).ravel()
        y, self._hp_zi = sosfilt(self._hp_sos, x64, zi=self._hp_zi)
        y, self._lp_zi = sosfilt(self._lp_sos, y, zi=self._lp_zi)
        return np.clip(y, -CLIP_LEVEL, CLIP_LEVEL).astype(np.float32).reshape(x.shape)


def _yin_pitch(frame: np.ndarray, fs: float, f_min: float=PITCH_MIN_HZ, f_max: float=PITCH_MAX_HZ, threshold: float=0.1) -> float:
    N = len(frame)
    tau_min = max(1, int(fs / f_max))
    tau_max = min(N // 2, int(fs / f_min))
    if tau_max <= tau_min:
        return 0.0
    d = np.zeros(tau_max + 1, dtype=np.float64)
    cm = np.zeros(tau_max + 1, dtype=np.float64)
    cm[0] = 1.0
    running_sum = 0.0
    x64 = frame.astype(np.float64)
    for tau in range(1, tau_max + 1):
        diff = x64[:N - tau] - x64[tau:N]
        d[tau] = float(np.dot(diff, diff))
        running_sum += d[tau]
        cm[tau] = d[tau] * tau / running_sum if running_sum > 0 else 1.0
    best_tau = -1
    for tau in range(tau_min, tau_max):
        if cm[tau] < threshold:
            while tau + 1 < tau_max and cm[tau + 1] < cm[tau]:
                tau += 1
            best_tau = tau
            break
    if best_tau < 1:
        return 0.0
    if 1 <= best_tau < tau_max:
        s0, s1, s2 = (cm[best_tau - 1], cm[best_tau], cm[best_tau + 1])
        denom = 2.0 * (2.0 * s1 - s0 - s2)
        offset = (s2 - s0) / denom if abs(denom) > 1e-10 else 0.0
        refined_tau = best_tau + offset
    else:
        refined_tau = float(best_tau)
    if refined_tau < 1.0:
        return 0.0
    return float(fs / refined_tau)


def _hz_to_midi(freq: float) -> float:
    if freq <= 0.0:
        return 0.0
    return 12.0 * np.log2(freq / 440.0) + 69.0


def _midi_to_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def _nearest_scale_note(midi: float, scale: list) -> float:
    octave = int(midi) // 12
    semitone = midi % 12.0
    distances = [(abs(semitone - s), s) for s in scale]
    distances += [(abs(semitone - (s + 12)), s + 12) for s in scale]
    best = min(distances, key=lambda x: x[0])[1]
    return float(octave * 12 + best)


def _correction_ratio(detected_hz: float, scale: list, strength: float) -> float:
    if detected_hz <= 0.0:
        return 1.0
    detected_midi = _hz_to_midi(detected_hz)
    target_midi = _nearest_scale_note(detected_midi, scale)
    corrected_midi = detected_midi + strength * (target_midi - detected_midi)
    target_hz = _midi_to_hz(corrected_midi)
    return target_hz / detected_hz


class OLAPitchShifter:

    def __init__(self, hop: int=BLOCK_SIZE // 4):
        self.hop = hop
        self._overlap = np.zeros(0, dtype=np.float32)

    def shift(self, block: np.ndarray, ratio: float) -> np.ndarray:
        if abs(ratio - 1.0) < 0.0001:
            return block
        x = block.ravel().astype(np.float32)
        N = len(x)
        stretched_len = max(1, int(round(N / ratio)))
        old_indices = np.linspace(0, N - 1, stretched_len)
        x_stretched = np.interp(old_indices, np.arange(N), x).astype(np.float32)
        if len(x_stretched) >= N:
            out = x_stretched[:N]
        else:
            out = np.zeros(N, dtype=np.float32)
            out[:len(x_stretched)] = x_stretched
        window = np.hanning(N).astype(np.float32)
        return out * window


class PhaseMatchedPitchShifter:

    def __init__(self, overlap=PHASE_OVERLAP, search=PHASE_SEARCH, max_block=BLOCK_SIZE, min_corr=PHASE_MIN_CORR):
        self.O = int(overlap)
        self.L = int(search)
        self.min_corr = float(min_corr)
        i = np.arange(self.O, dtype=np.float64)
        self._fade_in = 0.5 - 0.5 * np.cos(np.pi * (i + 0.5) / self.O)
        window = max_block + self.O + 2 * self.L
        self._hist_len = 2 * window + 8
        self._hist = np.zeros(self._hist_len, dtype=np.float64)
        self._tail = np.zeros(self.O, dtype=np.float64)
        self.last_lag = 0.0
        self.last_corr = 0.0
        self._prev_k = float(self.L)

    @property
    def latency(self) -> int:
        return self.O + self.L

    def _find_alignment(self, R: np.ndarray):
        O, L = (self.O, self.L)
        tail = self._tail
        e_t = float(np.dot(tail, tail))
        if e_t < 1e-10:
            return (float(L), 0.0)
        c = np.correlate(R, tail, mode='valid')
        r2 = np.concatenate(([0.0], np.cumsum(R * R)))
        e_r = r2[O:O + 2 * L + 1] - r2[:2 * L + 1]
        norm = c / np.sqrt(e_r * e_t + 1e-12)
        ks = np.arange(2 * L + 1)
        score = norm - 0.05 * np.abs(ks - self._prev_k) / L
        k = int(np.argmax(score))
        corr = float(norm[k])
        if corr < self.min_corr:
            return (float(L), corr)
        frac = 0.0
        if 0 < k < 2 * L:
            y0, y1, y2 = (norm[k - 1], norm[k], norm[k + 1])
            d = y0 - 2.0 * y1 + y2
            if d < -1e-12:
                frac = float(np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5))
        self._prev_k = k + frac
        return (k + frac, corr)

    def shift(self, block: np.ndarray, ratio: float) -> np.ndarray:
        x = np.asarray(block, dtype=np.float64).ravel()
        n = len(x)
        O, L = (self.O, self.L)
        ratio = float(np.clip(ratio, 0.5, 2.0))
        self._hist = np.concatenate((self._hist, x))[-self._hist_len:]
        hist = self._hist
        Hn = len(hist)
        grid = np.arange(Hn, dtype=np.float64)
        W = n + O + 2 * L

        def read(j):
            return np.interp(Hn - 1 - (W - 1 - j) * ratio, grid, hist)
        R = read(np.arange(2 * L + O, dtype=np.float64))
        start, corr = self._find_alignment(R)
        self.last_lag = start - L
        self.last_corr = corr
        seg = read(start + np.arange(n + O, dtype=np.float64))
        seg[:O] = self._tail * (1.0 - self._fade_in) + seg[:O] * self._fade_in
        self._tail = seg[n:n + O].copy()
        return seg[:n].astype(np.float32)


class AudioProcessingWorker:

    def __init__(self, scale=SCALE_SEMITONES, strength=PITCH_CORRECTION_STRENGTH, queue_blocks=QUEUE_BLOCKS):
        self.scale = scale
        self.strength = strength
        self.input_queue = queue.Queue(maxsize=queue_blocks)
        self.output_queue = queue.Queue(maxsize=queue_blocks)
        self.stop_event = threading.Event()
        self.worker_thread = None
        self.filter_bank = FilterBank(FS)
        self.shifter = PhaseMatchedPitchShifter() if PHASE_MATCH_ENABLED else OLAPitchShifter()
        self.processed_blocks = 0
        self.dropped_input_blocks = 0
        self.dropped_output_blocks = 0
        self.last_detected_hz = 0.0
        self.last_target_hz = 0.0
        self.last_shift_ratio = 1.0

    @property
    def latency_samples(self) -> int:
        return getattr(self.shifter, 'latency', 0)

    def start(self):
        if self.worker_thread is not None and self.worker_thread.is_alive():
            return
        self.stop_event.clear()
        self.worker_thread = threading.Thread(target=self._worker_loop, name='AudioProcessingWorker', daemon=True)
        self.worker_thread.start()

    def stop(self):
        self.stop_event.set()
        if self.worker_thread is not None:
            self.worker_thread.join(timeout=5.0)

    def submit(self, audio_block, block_id=None, block_when_full=False):
        item = (block_id, np.asarray(audio_block, dtype=np.float32).copy())
        try:
            if block_when_full:
                self.input_queue.put(item, timeout=5.0)
            else:
                self.input_queue.put_nowait(item)
            return True
        except queue.Full:
            self.dropped_input_blocks += 1
            return False

    def get_processed(self, timeout=0.0):
        try:
            return self.output_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _put_output(self, item):
        try:
            self.output_queue.put_nowait(item)
        except queue.Full:
            try:
                self.output_queue.get_nowait()
                self.dropped_output_blocks += 1
            except queue.Empty:
                pass
            try:
                self.output_queue.put_nowait(item)
            except queue.Full:
                self.dropped_output_blocks += 1

    def _process_block(self, audio_block: np.ndarray) -> np.ndarray:
        mono = audio_block.ravel()
        pe = self.filter_bank.apply_preemphasis(mono)
        detected_hz = _yin_pitch(pe, float(FS))
        ratio = _correction_ratio(detected_hz, self.scale, self.strength)
        self.last_detected_hz = detected_hz
        if detected_hz > 0.0:
            self.last_target_hz = detected_hz * ratio
            self.last_shift_ratio = ratio
        shifted = self.shifter.shift(mono, ratio)
        filtered = self.filter_bank.apply_output_filters(shifted.reshape(audio_block.shape))
        return filtered

    def _worker_loop(self):
        while not self.stop_event.is_set() or not self.input_queue.empty():
            try:
                item = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                self.input_queue.task_done()
                break
            block_id, audio_block = item
            processed = self._process_block(audio_block)
            self._put_output((block_id, processed))
            self.processed_blocks += 1
            self.input_queue.task_done()


def _spectrogram_db(sig, fs, nfft=2048):
    S, f, tt = mlab.specgram(sig, NFFT=nfft, Fs=fs, noverlap=nfft // 2, mode='magnitude')
    return (20.0 * np.log10(S + 1e-10), f, tt)


def _to_mono(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 2:
        return a.mean(axis=1)
    return a


def _pitch_track(sig, fs, frame_len, hop):
    times = []
    midis = []
    for s in range(0, len(sig) - frame_len, hop):
        frame = sig[s:s + frame_len].astype(np.float32)
        if np.max(np.abs(frame)) < 0.01:
            hz = 0.0
        else:
            hz = _yin_pitch(frame, float(fs))
        times.append((s + frame_len / 2) / fs)
        midis.append(_hz_to_midi(hz) if hz > 0 else np.nan)
    return (np.array(times), np.array(midis))


def _mean_cents_off(midis, scale):
    m = midis[np.isfinite(midis)]
    if m.size == 0:
        return float('nan')
    dev = []
    for v in m:
        d = [abs((v - s + 6) % 12 - 6) for s in scale]
        dev.append(min(d))
    return float(np.mean(dev) * 100.0)


def plot_before_after(original, processed, fs, out_path, scale=SCALE_SEMITONES, zoom_start_s=None, zoom_len_s=0.05, pitch_hop=BLOCK_SIZE, pitch_frame=BLOCK_SIZE):
    x = _to_mono(original)
    y = _to_mono(processed)
    n = min(len(x), len(y))
    x, y = (x[:n], y[:n])
    t = np.arange(n) / fs
    fig = plt.figure(figsize=(14, 12), facecolor='white')
    gs = fig.add_gridspec(4, 2, hspace=0.55, wspace=0.18)
    for col, (sig, name) in enumerate([(x, 'Before (original)'), (y, 'After (autotuned)')]):
        ax = fig.add_subplot(gs[0, col])
        ax.plot(t, sig, color='k', linewidth=0.5)
        ax.set_title(f'{name} - full waveform')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_ylim(-1.05, 1.05)
        ax.grid(True)
    zl = max(1, int(zoom_len_s * fs))
    if zoom_start_s is None:
        env = np.convolve(np.abs(x), np.ones(zl) / zl, mode='valid')
        z0 = int(np.argmax(env)) if len(env) else 0
    else:
        z0 = int(zoom_start_s * fs)
    z0 = max(0, min(z0, max(0, n - zl)))
    for col, (sig, name) in enumerate([(x, 'Before'), (y, 'After')]):
        ax = fig.add_subplot(gs[1, col])
        ax.plot(t[z0:z0 + zl], sig[z0:z0 + zl], color='k', linewidth=1.0)
        ax.set_title(f'{name} - zoomed ({zoom_len_s * 1000:.0f} ms)')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.grid(True)
    specs = [_spectrogram_db(x, fs), _spectrogram_db(y, fs)]
    vmax = max(s[0].max() for s in specs)
    vmin = vmax - 80.0
    for col, ((S, f, tt), name) in enumerate(zip(specs, ['Before', 'After'])):
        ax = fig.add_subplot(gs[2, col])
        im = ax.pcolormesh(tt, f, S, shading='auto', cmap='gray_r', vmin=vmin, vmax=vmax)
        ax.set_ylim(0, 5000)
        ax.set_title(f'{name} - spectrogram')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        fig.colorbar(im, ax=ax, label='dB', pad=0.01)
    tx, mx = _pitch_track(x, fs, pitch_frame, pitch_hop)
    ty, my = _pitch_track(y, fs, pitch_frame, pitch_hop)
    ax = fig.add_subplot(gs[3, :])
    finite = np.concatenate([mx[np.isfinite(mx)], my[np.isfinite(my)]])
    if finite.size:
        lo = int(np.floor(finite.min())) - 2
        hi = int(np.ceil(finite.max())) + 2
        for m in range(lo, hi + 1):
            if m % 12 in scale:
                ax.axhline(m, color='0.8', linewidth=0.8, zorder=0)
        ax.set_ylim(lo, hi)
    ax.plot(tx, mx, 'o--', color='0.55', markersize=3, linewidth=0.8, label='Before (detected)')
    ax.plot(ty, my, 'o-', color='k', markersize=3, linewidth=1.0, label='After (detected)')
    ax.set_title('Pitch track (MIDI note; grey lines = target scale notes)')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('MIDI note')
    ax.legend(loc='upper right')
    cents_before = _mean_cents_off(mx, scale)
    cents_after = _mean_cents_off(my, scale)
    fig.suptitle(f'Autotune evaluation   |   mean error to scale: before {cents_before:.0f} cents -> after {cents_after:.0f} cents', fontsize=14)
    fig.savefig(str(out_path), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved comparison plot: {out_path}  (error {cents_before:.0f} -> {cents_after:.0f} cents)')
    return out_path


class LiveAudioSystem:

    def __init__(self, scale=SCALE_SEMITONES, strength=PITCH_CORRECTION_STRENGTH):
        self.processor = AudioProcessingWorker(scale=scale, strength=strength)
        self.original_blocks = []
        self.processed_blocks = []
        self.next_input_id = 0
        self.pending_output = np.zeros((0, CHANNELS), dtype=np.float32)
        self.last_report_time = time.monotonic()
        self.callback_status_count = 0

    def start(self):
        self.processor.start()

    def audio_callback(self, indata, outdata, frames, time_info, status):
        if status:
            self.callback_status_count += 1
        input_block = indata.copy()
        self.original_blocks.append(input_block.copy())
        self.processor.submit(input_block, block_id=self.next_input_id, block_when_full=False)
        self.next_input_id += 1
        output_parts = []
        samples_needed = frames
        while samples_needed > 0:
            if len(self.pending_output) == 0:
                item = self.processor.get_processed(timeout=0.0)
                if item is None:
                    break
                _, processed_block = item
                self.processed_blocks.append(processed_block.copy())
                self.pending_output = processed_block
            take = min(samples_needed, len(self.pending_output))
            output_parts.append(self.pending_output[:take])
            self.pending_output = self.pending_output[take:]
            samples_needed -= take
        if output_parts:
            available = np.concatenate(output_parts, axis=0)
            outdata[:len(available)] = available
            if len(available) < frames:
                outdata[len(available):] = 0.0
        else:
            outdata.fill(0.0)
        now = time.monotonic()
        if now - self.last_report_time >= 2.0:
            p = self.processor
            detected = p.last_detected_hz
            target = p.last_target_hz
            ratio = p.last_shift_ratio
            phase_txt = ''
            if isinstance(p.shifter, PhaseMatchedPitchShifter):
                phase_txt = f' | Phase lag: {p.shifter.last_lag:+.1f} smp (corr {p.shifter.last_corr:.2f})'
            if detected > 0.0:
                detected_midi = _hz_to_midi(detected)
                target_midi = _hz_to_midi(target)
                note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
                det_note = note_names[int(round(detected_midi)) % 12]
                tgt_note = note_names[int(round(target_midi)) % 12]
                print(f'Detected: {detected:.1f} Hz ({det_note}) → Target: {target:.1f} Hz ({tgt_note}) | Ratio: {ratio:.4f} | Processed: {p.processed_blocks} | Dropped in: {p.dropped_input_blocks} out: {p.dropped_output_blocks}{phase_txt}')
            else:
                print(f'No pitch detected | Processed: {p.processed_blocks} | Dropped in: {p.dropped_input_blocks} out: {p.dropped_output_blocks}')
            self.last_report_time = now

    def save_recordings(self):
        original = None
        processed = None
        if self.original_blocks:
            original = np.concatenate(self.original_blocks, axis=0)
            sf.write(ORIGINAL_LIVE_FILENAME, original, FS)
            print('Saved original microphone audio:', ORIGINAL_LIVE_FILENAME)
        if self.processed_blocks:
            processed = np.concatenate(self.processed_blocks, axis=0)
            sf.write(PROCESSED_LIVE_FILENAME, processed, FS)
            print('Saved autotuned audio:', PROCESSED_LIVE_FILENAME)
        if original is not None and processed is not None:
            plot_before_after(original, processed, FS, LIVE_COMPARISON_FILENAME, scale=self.processor.scale)


def run_live_microphone(scale=SCALE_SEMITONES, strength=PITCH_CORRECTION_STRENGTH):
    system = LiveAudioSystem(scale=scale, strength=strength)
    system.start()
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    scale_notes = [note_names[s % 12] for s in scale]
    print('\nStarting live autotune.')
    print('Target scale :', scale_notes)
    print('Correction   :', f'{strength * 100:.0f}%')
    print('Sample rate  :', FS, 'Hz')
    print('Block size   :', BLOCK_SIZE, 'samples')
    print('Filters      : 80 Hz HP + 8 kHz LP + 3 kHz pre-emphasis')
    if PHASE_MATCH_ENABLED:
        lat = PHASE_OVERLAP + PHASE_SEARCH
        print(f'Phase match  : on (overlap {PHASE_OVERLAP}, search ±{PHASE_SEARCH}, +{1000.0 * lat / FS:.1f} ms latency)')
    print('Press Ctrl+C to stop.\n')
    try:
        with sd.Stream(samplerate=FS, blocksize=BLOCK_SIZE, channels=CHANNELS, dtype='float32', callback=system.audio_callback, latency='low'):
            while True:
                sd.sleep(200)
    except KeyboardInterrupt:
        print('\nStopping live audio...')
    finally:
        system.processor.stop()
        system.save_recordings()
        print('Live audio system stopped.')


def process_recorded_file(input_filename, scale=SCALE_SEMITONES, strength=PITCH_CORRECTION_STRENGTH):
    input_path = Path(input_filename).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f'Audio file not found: {input_path}')
    audio, samplerate = sf.read(str(input_path), dtype='float32', always_2d=True)
    if audio.size == 0:
        raise ValueError('The selected audio file contains no samples.')
    original_frames = len(audio)
    processor = AudioProcessingWorker(scale=scale, strength=strength)
    processor.start()
    latency = processor.latency_samples
    if latency:
        audio = np.concatenate([audio, np.zeros((latency, audio.shape[1]), dtype=audio.dtype)], axis=0)
    total_frames = len(audio)
    processed_blocks = []
    submitted_blocks = 0
    received_blocks = 0
    print(f'\nReading: {input_path}')
    print(f'Sample rate : {samplerate} Hz')
    print(f'Channels    : {audio.shape[1]}')
    print(f'Duration    : {original_frames / samplerate:.2f} s')
    print(f'Correction  : {strength * 100:.0f}%')
    try:
        for start in range(0, total_frames, BLOCK_SIZE):
            end = min(start + BLOCK_SIZE, total_frames)
            block = audio[start:end]
            if not processor.submit(block, block_id=submitted_blocks, block_when_full=True):
                raise RuntimeError('Could not submit audio block.')
            submitted_blocks += 1
            result = processor.get_processed(timeout=5.0)
            if result is None:
                raise TimeoutError('Timed out waiting for processed block.')
            block_id, processed_block = result
            if block_id != received_blocks:
                raise RuntimeError(f'Block order error: expected {received_blocks}, got {block_id}.')
            processed_blocks.append(processed_block)
            received_blocks += 1
            if received_blocks % 100 == 0:
                pct = 100.0 * received_blocks / max(1, submitted_blocks)
                print(f'  {pct:.0f}% — {received_blocks} blocks done')
    finally:
        processor.stop()
    processed_audio = np.concatenate(processed_blocks, axis=0)
    processed_audio = processed_audio[latency:latency + original_frames]
    output_path = input_path.with_name(input_path.stem + '_autotuned.wav')
    sf.write(str(output_path), processed_audio, samplerate)
    plot_path = output_path.with_suffix('.png')
    plot_before_after(audio[:original_frames], processed_audio, samplerate, plot_path, scale=scale)
    print(f'\nDone.')
    print(f'Input  peak : {float(np.max(np.abs(audio[:original_frames]))):.4f}')
    print(f'Output peak : {float(np.max(np.abs(processed_audio))):.4f}')
    print(f'Saved to    : {output_path}')
    print(f'Plot saved  : {plot_path}')
    play_choice = input('Play autotuned output now? (y/n): ').strip().lower()
    if play_choice == 'y':
        print('Playing. Ctrl+C to stop.')
        try:
            sd.play(processed_audio, samplerate=samplerate)
            sd.wait()
        except KeyboardInterrupt:
            sd.stop()
            print('\nPlayback stopped.')
    return output_path


SCALE_PRESETS = {'chromatic': list(range(12)), 'major': [0, 2, 4, 5, 7, 9, 11], 'minor': [0, 2, 3, 5, 7, 8, 10], 'pentatonic': [0, 2, 4, 7, 9], 'blues': [0, 3, 5, 6, 7, 10]}


def _choose_scale() -> list:
    print('\nAvailable scales:')
    for i, (name, notes) in enumerate(SCALE_PRESETS.items(), 1):
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        print(f'  {i}. {name:12s} {[note_names[n] for n in notes]}')
    raw = input('Select scale [1–5, default=1 chromatic]: ').strip()
    try:
        idx = int(raw) - 1
        name = list(SCALE_PRESETS.keys())[idx]
        print(f'Scale selected: {name}')
        return SCALE_PRESETS[name]
    except (ValueError, IndexError):
        print('Defaulting to chromatic.')
        return SCALE_PRESETS['chromatic']


def _choose_strength() -> float:
    raw = input(f'Correction strength 0.0–1.0 [default {PITCH_CORRECTION_STRENGTH}]: ').strip()
    try:
        v = float(raw)
        return float(np.clip(v, 0.0, 1.0))
    except ValueError:
        return PITCH_CORRECTION_STRENGTH


def main():
    print('=' * 55)
    print('AUTOTUNE + FILTER AUDIO SYSTEM')
    print('=' * 55)
    print('Signal chain: HP filter → pitch detect (YIN) →')
    print('              phase-matched pitch shift → LP filter')
    print('=' * 55)
    print('1. Live microphone autotune')
    print('2. Process a recorded audio file')
    print('3. Exit')
    choice = input('\nSelect (1/2/3): ').strip()
    if choice == '1':
        scale = _choose_scale()
        strength = _choose_strength()
        run_live_microphone(scale=scale, strength=strength)
    elif choice == '2':
        filename = input('Audio file path (e.g. vocals.wav): ').strip()
        scale = _choose_scale()
        strength = _choose_strength()
        process_recorded_file(filename, scale=scale, strength=strength)
    elif choice == '3':
        print('Exiting.')
    else:
        print('Invalid option.')


if __name__ == '__main__':
    try:
        main()
    except Exception as err:
        print('\nError:', err)
        raise