import cv2
import numpy as np
import time
import math

def record_webcam(output_file='input_video.avi', duration=10, fps=20, resolution=(640, 480)):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return False
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_file, fourcc, fps, resolution)
    start_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        cv2.imshow('Recording (ESC to stop)', frame)
        if cv2.waitKey(1) == 27 or (time.time() - start_time) > duration:
            break
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    return True

def moving_average(curve, radius=5):
    window_size = 2*radius + 1
    curve_padded = np.pad(curve, (radius, radius), mode='edge')
    curve_smoothed = np.convolve(curve_padded, np.ones(window_size)/window_size, mode='valid')
    return curve_smoothed

def smooth_trajectory(trajectory, radius=5):
    smoothed = np.copy(trajectory)
    for i in range(trajectory.shape[1]):
        smoothed[:, i] = moving_average(trajectory[:, i], radius)
    return smoothed

def fix_border(frame):
    s = frame.shape
    T = cv2.getRotationMatrix2D((s[1]/2, s[0]/2), 0, 1.04)
    return cv2.warpAffine(frame, T, (s[1], s[0]))

def stabilize_video(input_file='input_video.avi', output_file='stabilized_output.avi', smoothing_radius=30):
    cap = cv2.VideoCapture(input_file)
    ret, prev = cap.read()
    if not ret:
        return False
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    transforms = []
    while True:
        ret, curr = cap.read()
        if not ret:
            break
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
        if prev_pts is None:
            transforms.append([0, 0, 0])
            prev_gray = curr_gray
            continue
        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
        valid_prev_pts = prev_pts[status == 1]
        valid_curr_pts = curr_pts[status == 1]
        if len(valid_prev_pts) < 10:
            m = np.eye(2, 3)
        else:
            m, _ = cv2.estimateAffinePartial2D(valid_prev_pts, valid_curr_pts)
            if m is None:
                m = np.eye(2, 3)
        dx, dy = m[0, 2], m[1, 2]
        da = np.arctan2(m[1, 0], m[0, 0])
        transforms.append([dx, dy, da])
        prev_gray = curr_gray
    transforms = np.array(transforms)
    trajectory = np.cumsum(transforms, axis=0)
    smoothed_trajectory = smooth_trajectory(trajectory, radius=smoothing_radius)
    difference = smoothed_trajectory - trajectory
    transforms_smooth = transforms + difference
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ret, frame = cap.read()
    idx = 0
    out = cv2.VideoWriter(output_file, cv2.VideoWriter_fourcc(*'XVID'), fps, (w, h))
    while ret and idx < len(transforms_smooth):
        dx, dy, da = transforms_smooth[idx]
        m = np.zeros((2, 3), np.float32)
        m[0, 0] = np.cos(da)
        m[0, 1] = -np.sin(da)
        m[1, 0] = np.sin(da)
        m[1, 1] = np.cos(da)
        m[0, 2] = dx
        m[1, 2] = dy
        stabilized_frame = cv2.warpAffine(frame, m, (w, h))
        stabilized_frame = fix_border(stabilized_frame)
        out.write(stabilized_frame)
        ret, frame = cap.read()
        idx += 1
    cap.release()
    out.release()
    return True

def calculate_snr(img1, img2):
    noise = img1.astype(np.float32) - img2.astype(np.float32)
    signal_power = np.sum(img1.astype(np.float32)**2)
    noise_power = np.sum(noise**2)
    if noise_power == 0:
        return float('inf')
    return 10 * np.log10(signal_power / noise_power)

def calculate_psnr(img1, img2):
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10(255**2 / mse)

def calculate_temporal_variance(video_path):
    cap = cv2.VideoCapture(video_path)
    prev_gray = None
    diffs = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            diffs.append(np.mean(diff))
        prev_gray = gray
    cap.release()
    return np.var(diffs)

def evaluate_performance(input_video='input_video.avi', stabilized_video='stabilized_output.avi', output_file='performance_results.txt'):
    cap1 = cv2.VideoCapture(input_video)
    cap2 = cv2.VideoCapture(stabilized_video)
    snr_vals = []
    psnr_vals = []
    while True:
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        if not ret1 or not ret2:
            break
        snr_vals.append(calculate_snr(frame1, frame2))
        psnr_vals.append(calculate_psnr(frame1, frame2))
    cap1.release()
    cap2.release()
    
    avg_snr = np.mean(snr_vals)
    avg_psnr = np.mean(psnr_vals)
    itf_input = calculate_temporal_variance(input_video)
    itf_output = calculate_temporal_variance(stabilized_video)
    itf_improvement = itf_input - itf_output

    with open(output_file, 'w') as f:
        f.write("--- Performance Analysis ---\n")
        f.write(f"Average SNR: {avg_snr:.2f} dB\n")
        f.write(f"Average PSNR: {avg_psnr:.2f} dB\n")
        f.write(f"Temporal Variance (Original): {itf_input:.2f}\n")
        f.write(f"Temporal Variance (Stabilized): {itf_output:.2f}\n")
        f.write(f"ITF Improvement: {itf_improvement:.2f}\n")
        f.write("----------------------------\n")

    print(f"Performance results saved to {output_file}")


def main():
    if record_webcam(duration=10):
        print("Recording completed.")
        if stabilize_video():
            print("Stabilization completed.")
            evaluate_performance()
        else:
            print("Error during stabilization.")
    else:
        print("Error accessing webcam.")

if __name__ == "__main__":
    main()

