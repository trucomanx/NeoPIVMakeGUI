#!/usr/bin/python3

import os
import json
import statistics
from pathlib import Path

import numpy as np

from tqdm import tqdm

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image


# ──────────────────────────────────────────────
# Carregamento de imagens
# ──────────────────────────────────────────────

def carregar_imagens(paths: list[str], verbose: bool = False) -> tuple[torch.Tensor, list[str]]:
    """
    Carrega imagens a partir de uma lista de caminhos e valida que todas
    têm o mesmo tamanho.

    Returns:
        batch: tensor (N, C, H, W) em float [0, 1].
        nomes: lista com os nomes dos arquivos.

    Raises:
        FileNotFoundError: se nenhuma imagem válida for encontrada.
        ValueError: se as imagens tiverem tamanhos diferentes.
    """
    to_tensor = transforms.ToTensor()
    tensores, nomes = [], []
    tamanho_ref: tuple | None = None

    for path in paths:
        p = Path(path)
        if not p.exists():
            print(f"  [aviso] Arquivo não encontrado, ignorado: {p}")
            continue

        img = Image.open(p).convert("RGB")

        if tamanho_ref is None:
            tamanho_ref = img.size
        elif img.size != tamanho_ref:
            raise ValueError(
                f"Tamanho inconsistente em '{p.name}': "
                f"esperado {tamanho_ref}, encontrado {img.size}."
            )

        tensores.append(to_tensor(img))
        nomes.append(p.name)
        if verbose:
            print(f"  [carregada] {p.name}  {img.size}")

    if not tensores:
        raise FileNotFoundError("Nenhuma imagem válida foi carregada.")

    batch = torch.stack(tensores)                   # (N, C, H, W)
    if verbose:
        print(f"\nTotal carregado: {len(nomes)} imagem(ns) | batch shape: {list(batch.shape)}\n")
    return batch, nomes


# ──────────────────────────────────────────────
# Criação do filtro médio
# ──────────────────────────────────────────────

def criar_filtro_medio(M: int, N: int, canais: int) -> torch.Tensor:
    """
    Cria um filtro médio (box filter) de tamanho M×M para `canais` canais.

    Returns:
        kernel: tensor (canais, 1, M, N) normalizado.

    Raises:
        ValueError: se M ou N for par.
    """
    if M % 2 == 0:
        raise ValueError(
            f"M deve ser ímpar para convolução 'same' simétrica. Recebido: M={M}."
        )

    if N % 2 == 0:
        raise ValueError(
            f"N deve ser ímpar para convolução 'same' simétrica. Recebido: N={N}."
        )

    kernel = torch.ones(canais, 1, M, N) / (M * N)
    return kernel


# ──────────────────────────────────────────────
# Convolução "same" em batch
# ──────────────────────────────────────────────

def aplicar_convolucao(
    batch: torch.Tensor,
    M: int,
    N: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Aplica convolução com filtro médio M×M (padding='same') em todo o batch
    de uma só vez.

    Args:
        batch: tensor.

    Returns:
        resultado: tensor convoluído, movido de volta para CPU.
    """
    canais  = batch.shape[1]
    kernel  = criar_filtro_medio(M, N, canais).to(device)

    resultado = F.conv2d(
        batch.to(device), kernel,
        padding=(M // 2, N // 2),
        groups=canais,
    )
    return resultado.cpu()


# ──────────────────────────────────────────────
# Cálculo do desvio padrão local
# ──────────────────────────────────────────────

def calcular_sigma_local(
    batch_X: torch.Tensor,
    batch_meanX: torch.Tensor,
    M: int,
    N: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Calcula o desvio padrão local pixel a pixel:
        sigma(x) = sqrt( E[(X - E[X])^2] )

    Args:
        batch_X:     tensor original  (?, C, H, W).
        batch_meanX: média local       (?, C, H, W).
        M: tamanho do filtro.
        N: tamanho do filtro.
        device: dispositivo PyTorch.

    Returns:
        batch_sigmaX: tensor (?, C, H, W) com o desvio padrão local.
    """
    batch_var   = aplicar_convolucao((batch_X - batch_meanX) ** 2, M, N, device)
    batch_sigma = torch.sqrt(batch_var.clamp(min=0))
    return batch_sigma

# ──────────────────────────────────────────────
# Salvamento dos resultados
# ──────────────────────────────────────────────

def salvar_resultados(
    batch: torch.Tensor,
    nomes: list[str],
    pasta_saida: str,
    normalizar: bool = False,
    verbose = False
) -> None:
    """
    Salva cada imagem do batch como PNG na pasta de saída.

    Args:
        batch:       tensor (N, C, H, W).
        nomes:       lista com nomes originais dos arquivos.
        pasta_saida: caminho da pasta de destino.
        normalizar:  se True, estica cada imagem individualmente entre o seu
                     mínimo e máximo (min-max scaling), aproveitando toda a
                     gama de [0, 1] sem cortar negativos.
                     Se False, aplica apenas clamp(0, 1).
    """
    Path(pasta_saida).mkdir(parents=True, exist_ok=True)

    for tensor, nome in zip(batch, nomes):
        if normalizar:
            t_min = tensor.min()
            t_max = tensor.max()
            tensor = (tensor - t_min) / (t_max - t_min).clamp(min=1e-8)
        else:
            tensor = tensor.clamp(0, 1)

        destino = Path(pasta_saida) / f"{Path(nome).stem}_conv.png"
        save_image(tensor, destino)
        if verbose:
            print(f"  [salva] {destino}")

    if verbose:
        print(f"\nResultados salvos em '{pasta_saida}'.")


# ──────────────────────────────────────────────
# Separar imagem de referência do batch
# ──────────────────────────────────────────────

def separar_referencia(
    batch: torch.Tensor,
    nomes: list[str],
    idx: int = 0,
) -> tuple[torch.Tensor, list[str], torch.Tensor, str]:
    """
    Retira uma imagem do batch para usar como referência (template).

    Args:
        batch: tensor (N, C, H, W).
        nomes: lista de nomes correspondentes.
        idx:   índice da imagem a retirar (default: 0, a primeira).

    Returns:
        batch_restante:  tensor (N-1, C, H, W) sem a imagem retirada.
        nomes_restantes: lista de nomes sem o nome retirado.
        ref:             tensor (1, C, H, W) — imagem de referência.
        nome_ref:        nome do arquivo de referência.
    """
    if not (0 <= idx < batch.shape[0]):
        raise IndexError(f"idx={idx} fora do intervalo [0, {batch.shape[0]-1}].")

    ref             = batch[idx].unsqueeze(0)           # (1, C, H, W)
    nome_ref        = nomes[idx]
    batch_restante  = torch.cat([batch[:idx], batch[idx+1:]], dim=0)
    nomes_restantes = nomes[:idx] + nomes[idx+1:]

    print(f"  Referência: '{nome_ref}'")
    print(f"  Batch restante: {list(batch_restante.shape)}\n")
    return batch_restante, nomes_restantes, ref, nome_ref


# ──────────────────────────────────────────────
# Extracção de ROI rotacionada
# ──────────────────────────────────────────────

def extrair_roi(
    imagem: torch.Tensor,
    centro: tuple[int, int],
    tamanho: tuple[int, int],
    theta_graus: float,
) -> torch.Tensor:
    """
    Extrai uma ROI retangular rotacionada de uma imagem usando amostragem afim.

    A transformação é:
        1. Translada o centro da ROI para a origem.
        2. Aplica a rotação -theta (para que a ROI fique alinhada com os eixos).
        3. Amostra os pixels no espaço original com interpolação bilinear.

    Args:
        imagem:      tensor (1, C, H, W) ou (C, H, W) — imagem de entrada.
        centro:      (cx, cy) em pixels — centro da ROI na imagem original.
                     Convenção: cx = coluna (eixo x), cy = linha (eixo y).
        tamanho:     (largura, altura) da ROI em pixels.
        theta_graus: ângulo de rotação da ROI em graus (sentido anti-horário).

    Returns:
        roi: tensor (1, C, altura, largura) com a ROI extraída.
    """
    if imagem.dim() == 3:
        imagem = imagem.unsqueeze(0)                    # (1, C, H, W)

    _, C, H, W = imagem.shape
    cx, cy     = centro
    roi_w, roi_h = tamanho
    theta_rad  = torch.tensor(theta_graus * 3.141592653589793 / 180.0)

    cos_t = torch.cos(-theta_rad)
    sin_t = torch.sin(-theta_rad)

    # Matriz de transformação afim 2×3:
    # Roda os eixos da ROI e translada o centro para as coordenadas normalizadas.
    # Coordenadas normalizadas: [-1, 1] x [-1, 1] mapeiam para [0, W] x [0, H].
    #
    # A grid_sample espera a transformação do espaço de saída para o de entrada,
    # por isso rodamos com -theta.
    scale_x = 2.0 / W                                  # pixel → coord. normalizada
    scale_y = 2.0 / H

    # Centro da ROI em coordenadas normalizadas
    cx_n = cx * scale_x - 1.0
    cy_n = cy * scale_y - 1.0

    # Escalonamento da ROI para coordenadas normalizadas
    sx = roi_w / W
    sy = roi_h / H

    theta_afim = torch.tensor([[
        [ cos_t * sx,  sin_t * sy,  cx_n],
        [-sin_t * sx,  cos_t * sy,  cy_n],
    ]], dtype=torch.float32)                            # (1, 2, 3)

    grid = F.affine_grid(theta_afim, (1, C, roi_h, roi_w), align_corners=True)
    roi  = F.grid_sample(imagem.float(), grid, mode="bilinear",
                         padding_mode="border", align_corners=True)
    
    # Normalização NCC/PCC do template
    roi = roi - roi.mean(dim=(2,3), keepdim=True)
    roi = roi / (roi.pow(2).mean(dim=(2,3), keepdim=True).sqrt() + 1e-8)
    
    return roi  # (1, C, roi_h, roi_w)


# ──────────────────────────────────────────────
# Correlação cruzada da ROI com o batch
# ──────────────────────────────────────────────

def correlacionar_roi_batch(
    roi: torch.Tensor,
    batch: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Correlaciona a ROI (usada como kernel) com cada imagem do batch.
    A operação é uma correlação cruzada 2D depthwise com padding 'same',
    produzindo um mapa de resposta do mesmo tamanho que as imagens do batch.

    Args:
        roi:    tensor (1, C, roi_h, roi_w) — template/kernel.
        batch:  tensor (N, C, H, W) — imagens a pesquisar.
        device: dispositivo PyTorch.

    Returns:
        resposta: tensor (N, C, H, W) com os mapas de correlação.
    """
    _, C, roi_h, roi_w = roi.shape
    pad_h = roi_h // 2
    pad_w = roi_w // 2

    # Kernel depthwise: (C, 1, roi_h, roi_w)
    kernel = roi.squeeze(0).unsqueeze(1).to(device)     # (C, 1, roi_h, roi_w)


    entrada  = batch.to(device)
    resposta = F.conv2d(entrada, kernel, padding=(pad_h, pad_w), groups=C)
    resposta = resposta / (roi_h * roi_w)
    
    return resposta.cpu()  # (N, C, H, W)

def preprocessing(paths: list[str], M: int, N: int, device):
    print("── Carregando imagens ──────────────────────")
    batch_X, nomes = carregar_imagens(paths)

    batch_meanX = aplicar_convolucao(batch_X, M, N, device)
    #print(f"  batch_meanX shape: {list(batch_meanX.shape)}\n")

    batch_sigmaX = calcular_sigma_local(batch_X, batch_meanX, M, N, device)
    #print(f"  batch_sigmaX shape: {list(batch_sigmaX.shape)}\n")

    batch_normX = (batch_X - batch_meanX) / batch_sigmaX.clamp(min=1e-8)
    print(f"  batch_normX shape: {list(batch_normX.shape)}\n")
       
    return batch_normX, nomes

def carregar_rois(path: str) -> list[tuple[int, int, int, int]]:
    """
    Lê um arquivo de texto com definições de ROIs.
    Cada linha deve conter 4 inteiros separados por espaços:
        cy cx n_linhas n_colunas
    Linhas vazias e comentários (iniciados com '#') são ignorados.

    Returns:
        Lista de tuplas (cy, cx, n_linhas, n_colunas).

    Raises:
        FileNotFoundError: se o arquivo não existir.
        ValueError: se alguma linha tiver formato inválido.
    """
    rois: list[tuple[int, int, int, int]] = []
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"Arquivo de ROIs não encontrado: {p}")

    with p.open() as f:
        for n_linha, linha in enumerate(f, start=1):
            linha = linha.strip()
            if not linha or linha.startswith("#"):
                continue

            partes = linha.split()
            if len(partes) != 4:
                raise ValueError(
                    f"Linha {n_linha}: esperados 4 valores, encontrados {len(partes)}: '{linha}'"
                )

            try:
                cy, cx, n_linhas, n_colunas = map(int, partes)
            except ValueError:
                raise ValueError(
                    f"Linha {n_linha}: todos os valores devem ser inteiros: '{linha}'"
                )

            rois.append((cy, cx, n_linhas, n_colunas))

    print(f"  [rois] {len(rois)} ROI(s) carregada(s) de '{p.name}'")
    return rois
    
def save_roi(roi, roi_dir, filename, verbose: bool = False):
    # Salvar a ROI usada como template
    pasta_roi = Path(roi_dir)
    pasta_roi.mkdir(parents=True, exist_ok=True)
    roi_norm = (roi.squeeze(0) - roi.min()) / (roi.max() - roi.min()).clamp(min=1e-8)
    nome_roi = pasta_roi / filename
    save_image(roi_norm, nome_roi)
    if verbose:
        print(f"  [ROI salva] {nome_roi}")

def refinar_subpixel_2d(mapa: torch.Tensor, linha: int, coluna: int, valor: float):
    """
    Refinamento subpixel via ajuste quadrático 2D (janela 3x3).
    Retorna (linha_sub, coluna_sub).
    
    Superfície quadrática ajustada:
        f(x,y) = a*x^2 + b*y^2 + c*x*y + d*x + e*y + f

    O máximo ocorre onde o gradiente é zero:
        df/dx = 2*a*x + c*y + d = 0
        df/dy = 2*b*y + c*x + e = 0

    Isso gera o sistema linear 2x2:
        [ 2*a   c  ] [ x ] = -[ d ]
        [  c   2*b ] [ y ]    [ e ]

    Ou de forma compacta:
        H * [x y]^T = -g
    onde
        H = [ 2*a   c  ]
            [  c   2*b ]

        g = [ d ]
            [ e ]

    Resolvendo:
        [x y]^T = - H^{-1} * g

    Esse (x,y) é o deslocamento subpixel relativo ao centro da janela 3x3.
    """

    H, W = mapa.shape

    # Não aplicar na borda
    if linha <= 0 or linha >= H-1 or coluna <= 0 or coluna >= W-1:
        return float(linha), float(coluna), float(valor)

    # Extrair janela 3x3
    janela = mapa[linha-1:linha+2, coluna-1:coluna+2]

    # Coordenadas locais (-1, 0, 1)
    coords = []
    valores = []

    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            coords.append([dx*dx, dy*dy, dx*dy, dx, dy, 1])
            valores.append(janela[dy+1, dx+1].item())

    A = torch.tensor(coords, dtype=torch.float32)
    bvec = torch.tensor(valores, dtype=torch.float32)

    # Resolver mínimos quadrados
    resultado = torch.linalg.lstsq(A, bvec.unsqueeze(1))
    coef = resultado.solution[:6]

    a, b, c, d, e, f_ = coef.squeeze()

    # Construir Hessiana
    H_mat = torch.tensor([[2*a, c],
                          [c, 2*b]])

    g = torch.tensor([d, e])

    # Verificar se é máximo (Hessiana negativa definida)
    det = torch.det(H_mat)
    
    if det <= 1e-6 or H_mat[0,0] >= 0:
        return float(linha), float(coluna), float(valor)

    # Resolver sistema
    try:
        delta = torch.linalg.solve(H_mat, -g)
    except:
        return float(linha), float(coluna), float(valor)

    dx, dy = delta

    # Critério de estabilidade
    if abs(dx) > 0.5 or abs(dy) > 0.5:
        return float(linha), float(coluna), float(valor)
    
    new_value = a*dx*dx + b*dy*dy + c*dx*dy + d*dx + e*dy + f_

    return float(linha + dy), float(coluna + dx), float(new_value)


def encontrar_melhor_match(
    resposta: torch.Tensor,
) -> tuple[int, int, float]:
    """
    Encontra a posição de maior correlação num mapa de resposta.

    Args:
        resposta: tensor (1, C, H, W) — mapa de correlação de UMA imagem.

    Returns:
        (linha, coluna, valor) do pixel com maior resposta (média dos canais).
            
        
    """
    # Média dos canais → (H, W)
    mapa = resposta.squeeze(0).mean(dim=0)
    
    valor, idx_flat = mapa.flatten().max(dim=0)
    linha  = int(idx_flat // mapa.shape[1])
    coluna = int(idx_flat %  mapa.shape[1])
    
    # Refinamento subpixel
    linha_sub, coluna_sub, valor_sub = refinar_subpixel_2d(mapa, linha, coluna, float(valor))
    
    return linha_sub, coluna_sub, valor_sub
    
    
def detectar_outliers(melhor_match: list[dict]) -> list[dict]:
    """
    Detecta outliers nos valores de correlação usando o critério IQR.
    Marca cada entrada com 'outlier': True/False.
    """

    
    valores = [m["value"] for m in melhor_match]
    
    
    valores_sorted = sorted(valores)
    n = len(valores_sorted)

    if n < 4:
        for m in melhor_match:
            m["outlier"] = False
        return melhor_match

    q1 = statistics.median(valores_sorted[:n//2])
    q3 = statistics.median(valores_sorted[(n+1)//2:])
    iqr = q3 - q1
    
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    
    for m in melhor_match:
        m["outlier"] = not (lower <= m["value"] <= upper)
    
    return melhor_match

def print_fold(cy,cx,n_linhas,n_colunas, melhor_match):
    print("\n══ Melhores matches ════════════════════════════════════════")
    print(f"pos=({cy}, {cx})", f"tamanho=({n_linhas}x{n_colunas})")
    for m in melhor_match:
        flag = "  ⚠ OUTLIER" if m["outlier"] else ""
        print(
            f"  {m['image']:<30}  "
            f"roi={m['roi_idx']}  "
            f"theta={m['theta']:5.2f}°  "
            f"pos=({m['line']:.4f}, {m['column']:.4f})  "
            f"tamanho=({m['n_lines']}x{m['n_columns']})  "
            f"val={m['value']:.4f}"
            f"{flag}"
        )

# ──────────────────────────────────────────────
# Pipeline principal
# ──────────────────────────────────────────────

def pipeline(   paths: list[str],
                rois_path: str, 
                factor: float = 1.0, 
                angle_min: float = 0.0,
                angle_max: float = 4.0,  
                angle_steps: int = 21,
                pasta_saida: str = "output") -> None:
    """
    Orquestra o pipeline completo:
        carregar → normalizar → separar ref → extrair ROI → correlacionar → salvar
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}\n")
    
    rois = carregar_rois(rois_path)

    media_linhas  = round(sum(r[2] for r in rois) / len(rois))
    media_colunas = round(sum(r[3] for r in rois) / len(rois))
    

    M = max(1,int(factor * media_linhas));  M = M if M % 2 != 0 else M + 1
    N = max(1,int(factor * media_colunas)); N = N if N % 2 != 0 else N + 1

    batch_normX, nomes = preprocessing(paths, M, N, device)

    print("── Salvando batch_normX ────────────────────")
    #salvar_resultados(batch_meanX,  nomes,      os.path.join(pasta_saida, "mean"))
    #salvar_resultados(batch_sigmaX, nomes,      os.path.join(pasta_saida, "sigma"))
    salvar_resultados(batch_normX,  nomes,      os.path.join(pasta_saida, "norm"), normalizar=True)

    batch_rest, nomes_rest, ref, nome_ref = separar_referencia(batch_normX, nomes)

    print("── Init ────────────────────────────────────")
    
    report = { nome:{} for nome in nomes}
    
    for idx, (cy, cx, n_linhas, n_colunas) in enumerate(rois):

        melhor_match = [{
            "image": nome,
            "value": -float("inf"),
            "line": None,
            "column": None,
            "n_lines": None,
            "n_columns": None,
            "theta": None,
            "roi_idx": idx,
        } for nome in nomes_rest]

        
        report[nome_ref][idx]={
            "value"   : 1.0,
            "line"    : cy,
            "column"   : cx,
            "n_lines" : n_linhas,
            "n_columns": n_colunas,
            "theta"    : 0.0,
            "outlier": False
        }

        thetas = np.linspace(angle_min, angle_max, angle_steps)
        for ida, roi_theta in enumerate(tqdm(thetas, desc=f"roi={idx:3d} thetas")):

            roi = extrair_roi(
                ref,
                centro=(cx, cy),          # sua função usa (coluna, linha)
                tamanho=(n_colunas, n_linhas),  # (largura, altura)
                theta_graus=roi_theta,
            )

            resposta = correlacionar_roi_batch(roi, batch_rest, device)


            # ── Verificar se é o melhor match por imagem ──────────
            for i, nome in enumerate(nomes_rest):
                linha_m, col_m, val_m = encontrar_melhor_match(resposta[i].unsqueeze(0))
                if val_m > melhor_match[i]["value"]:
                    melhor_match[i] = {
                        "image"   : nome,
                        "value"   : val_m,
                        "line"    : linha_m,
                        "column"   : col_m,
                        "n_lines" : n_linhas,
                        "n_columns": n_colunas,
                        "theta"    : roi_theta,
                        "roi_idx"  : idx,
                    }


            '''
            salvar_resultados(  resposta, 
                                nomes_rest, 
                                os.path.join(pasta_saida, f"correlacao_{idx}_{roi_theta:.3f}"),  
                                normalizar=True)

            
            roi_dir  = os.path.join(pasta_saida, "roi")
            filename = f"roi_{idx}_{roi_theta:.3f}.png"
            save_roi(roi, roi_dir, filename)
            '''
            
        # ── Relatório final ───────────────────────────────────────────
        melhor_match = detectar_outliers(melhor_match)
        
        for i, nome in enumerate(nomes_rest):
            report[nome][idx]=melhor_match[i].copy()
            report[nome][idx].pop("image", None)
            report[nome][idx].pop("roi_idx", None)
        
        print_fold(cy,cx,n_linhas,n_colunas, melhor_match)

    #print(json.dumps(report, indent=2))
    return report

# ──────────────────────────────────────────────
# 10. Main — edite aqui as suas entradas
# ──────────────────────────────────────────────

if __name__ == "__main__":
    imagens = [
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10000.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10001.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10002.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10003.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10004.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10005.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10006.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10007.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10008.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10009.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10010.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10011.bmp",
        "/mnt/boveda/DATASETs/civil/PC6/8 Bit/Escala 0.25//8 Bit-10012.bmp",
    ]


    report = pipeline(  paths=imagens, 
                        rois_path="listregionsdat.listregions",
                        factor= 1.0, 
                        angle_min = -4.0,
                        angle_max = +4.0,  
                        angle_steps = 41,
                        pasta_saida="output")
    
    with open(os.path.join("output","dados.json"), 'w') as f:
        json.dump(report, f, indent=2)

