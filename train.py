import torch

def function(object_data: torch.Tensor, width: int, height: int, pitch: float, wavelength: float) -> torch.Tensor:
    device = object_data.device
    
    if object_data.numel() == 0:
        return torch.zeros((height, width), dtype=torch.complex64, device=device)
    
    # object_data is expected to be (N, 3) with columns [x_i, y_i, z_i] or similar
    # Based on the problem description, we need point coordinates.
    # Let's assume object_data contains points with x, y, z coordinates.
    # The shape might be (N, 3) or (N, 4) etc. Let's extract x, y, z.
    # Typically for holography, object_data might be (N, 3) where each row is (x_i, y_i, z_i)
    
    N = object_data.shape[0]
    
    # Extract coordinates
    # Assuming object_data[:, 0] = x_i, object_data[:, 1] = y_i, object_data[:, 2] = z_i
    x_pts = object_data[:, 0].float()
    y_pts = object_data[:, 1].float()
    z_pts = object_data[:, 2].float()
    
    # Hologram plane coordinates
    hologram_x = pitch * torch.arange(-width // 2, width // 2, device=device, dtype=torch.float32)  # (W,)
    hologram_y = pitch * torch.arange(-height // 2, height // 2, device=device, dtype=torch.float32)  # (H,)
    
    k = 2.0 * torch.pi / wavelength
    
    # Fresnel/paraxial approximation:
    # U(x,y) = sum_i A_i * (exp(ikz_i)/z_i) * exp(ik(x-x_i)^2/(2z_i)) * exp(ik(y-y_i)^2/(2z_i))
    # 
    # We can separate the x and y dependencies:
    # For each point i, the contribution to pixel (h, w) is:
    # C_i * F_i[h] * G_i[w]
    # where C_i = exp(ikz_i)/z_i (assuming amplitude A_i = 1, or include amplitude if present)
    # F_i[h] = exp(ik(y_h - y_i)^2 / (2*z_i))
    # G_i[w] = exp(ik(x_w - x_i)^2 / (2*z_i))
    #
    # The total field U[h, w] = sum_i C_i * F_i[h] * G_i[w]
    # This can be computed as: U = F^T @ diag(C) @ G
    # Or more efficiently: U = (F * C[:, None])^T @ G ... wait let me think about dimensions.
    #
    # F is (N, H): F[i, h] = exp(ik(y_h - y_i)^2 / (2*z_i))
    # G is (N, W): G[i, w] = exp(ik(x_w - x_i)^2 / (2*z_i))
    # C is (N,): C[i] = exp(ikz_i) / z_i
    #
    # U[h, w] = sum_i C[i] * F[i, h] * G[i, w]
    # 
    # Let F_scaled[i, h] = C[i] * F[i, h]  -> shape (N, H)
    # Then U[h, w] = sum_i F_scaled[i, h] * G[i, w] = (F_scaled^T @ G)[h, w]
    # F_scaled^T is (H, N), G is (N, W), so result is (H, W). Correct.
    
    # Compute F: (N, H)
    # y_pts: (N,), hologram_y: (H,)
    # diff_y = hologram_y[None, :] - y_pts[:, None]  -> (N, H)
    diff_y = hologram_y.unsqueeze(0) - y_pts.unsqueeze(1)  # (N, H)
    F = torch.exp(1j * k * diff_y ** 2 / (2.0 * z_pts.unsqueeze(1)))  # (N, H)
    
    # Compute G: (N, W)
    # x_pts: (N,), hologram_x: (W,)
    # diff_x = hologram_x[None, :] - x_pts[:, None]  -> (N, W)
    diff_x = hologram_x.unsqueeze(0) - x_pts.unsqueeze(1)  # (N, W)
    G = torch.exp(1j * k * diff_x ** 2 / (2.0 * z_pts.unsqueeze(1)))  # (N, W)
    
    # Compute C: (N,)
    C = torch.exp(1j * k * z_pts) / z_pts  # (N,)
    
    # Scale F by C
    F_scaled = F * C.unsqueeze(1)  # (N, H)
    
    # Compute U = F_scaled^T @ G -> (H, W)
    U = torch.matmul(F_scaled.t(), G)  # (H, W)
    
    return U
