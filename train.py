import torch

def function(object_data: torch.Tensor, width: int, height: int, pitch: float, wavelength: float) -> torch.Tensor:
    device = object_data.device
    N = object_data.shape[0]
    
    if N == 0:
        return torch.zeros((height, width), dtype=torch.complex64, device=device)
    
    # Extract coordinates: object_data has exactly 3 columns (x, y, z)
    x = object_data[:, 0]
    y = object_data[:, 1]
    z = object_data[:, 2]
    
    k = 2.0 * torch.pi / wavelength
    
    # Bin into K_z=4 z-bins
    K_z = 4
    z_min = z.min()
    z_max = z.max()
    if z_min == z_max:
        z_min -= 1e-6
        z_max += 1e-6
    
    bin_width = (z_max - z_min) / K_z
    bin_indices = torch.floor((z - z_min) / bin_width).long()
    bin_indices = torch.clamp(bin_indices, 0, K_z - 1)
    
    # Hologram grid coordinates
    hologram_x = pitch * torch.arange(-width // 2, width // 2, device=device, dtype=torch.float32)
    hologram_y = pitch * torch.arange(-height // 2, height // 2, device=device, dtype=torch.float32)
    
    # Create meshgrid for the hologram plane
    X, Y = torch.meshgrid(hologram_x, hologram_y, indexing='xy')
    # X shape: (height, width), Y shape: (height, width)
    
    result = torch.zeros((height, width), dtype=torch.complex64, device=device)
    
    # Frequency grid for band-limiting
    fx = torch.fft.fftfreq(width, d=pitch, device=device)
    fy = torch.fft.fftfreq(height, d=pitch, device=device)
    FX, FY = torch.meshgrid(fx, fy, indexing='xy')
    # Optical passband: |f| <= 1/(2*wavelength) approximately, but for Fresnel propagation
    # The transfer function H(fx, fy) = exp(i*k*z*sqrt(1 - (lambda*fx)^2 - (lambda*fy)^2))
    # For band-limiting, we need to ensure the argument of sqrt is non-negative
    # lambda*fx and lambda*fy must satisfy (lambda*fx)^2 + (lambda*fy)^2 <= 1
    
    for bin_idx in range(K_z):
        mask = (bin_indices == bin_idx)
        if not mask.any():
            continue
        
        xb = x[mask]
        yb = y[mask]
        zb = z[mask]
        
        # Pre-phase correction: A_i = exp(ikz_i)/z_i * exp(-ik(x_i^2+y_i^2)/(2z_i))
        r2 = xb * xb + yb * yb
        pre_phase = torch.exp(1j * k * zb) / zb * torch.exp(-1j * k * r2 / (2.0 * zb))
        
        # Bilinear scatter onto (H, W) complex map
        px = xb / pitch + width // 2
        py = yb / pitch + height // 2
        
        px = torch.clamp(px, 0, width - 1)
        py = torch.clamp(py, 0, height - 1)
        
        x0 = torch.floor(px).long()
        y0 = torch.floor(py).long()
        x1 = torch.clamp(x0 + 1, 0, width - 1)
        y1 = torch.clamp(y0 + 1, 0, height - 1)
        
        fx_w = px - x0.float()
        fy_w = py - y0.float()
        
        bin_map = torch.zeros((height, width), dtype=torch.complex64, device=device)
        
        def scatter_complex(target, indices, values, weights):
            real_vals = values.real * weights
            imag_vals = values.imag * weights
            target.view(-1).real.scatter_add_(0, indices, real_vals)
            target.view(-1).imag.scatter_add_(0, indices, imag_vals)
        
        idx1 = y0 * width + x0
        w1 = (1 - fx_w) * (1 - fy_w)
        scatter_complex(bin_map, idx1, pre_phase, w1)
        
        idx2 = y0 * width + x1
        w2 = fx_w * (1 - fy_w)
        scatter_complex(bin_map, idx2, pre_phase, w2)
        
        idx3 = y1 * width + x0
        w3 = (1 - fx_w) * fy_w
        scatter_complex(bin_map, idx3, pre_phase, w3)
        
        idx4 = y1 * width + x1
        w4 = fx_w * fy_w
        scatter_complex(bin_map, idx4, pre_phase, w4)
        
        # Compute PSF using angular spectrum method with band-limiting
        z_bin_center = z_min + (bin_idx + 0.5) * bin_width
        
        # Angular spectrum transfer function: H(fx, fy) = exp(i*k*z*sqrt(1 - (lambda*fx)^2 - (lambda*fy)^2))
        # Band-limit: only where (lambda*fx)^2 + (lambda*fy)^2 <= 1
        lambda_sq_fx_sq = (wavelength * FX) ** 2
        lambda_sq_fy_sq = (wavelength * FY) ** 2
        arg = 1.0 - lambda_sq_fx_sq - lambda_sq_fy_sq
        
        # Create mask for valid frequencies
        valid_mask = arg >= 0
        
        # Compute sqrt only for valid frequencies
        sqrt_arg = torch.where(valid_mask, torch.sqrt(torch.clamp(arg, min=0)), torch.zeros_like(arg))
        
        # Transfer function
        H = torch.exp(1j * k * z_bin_center * sqrt_arg)
        H = torch.where(valid_mask, H, torch.zeros_like(H))
        
        # FFT convolution
        bin_map_fft = torch.fft.fft2(bin_map)
        convolved = torch.fft.ifft2(bin_map_fft * H)
        
        result += convolved
    
    return result
