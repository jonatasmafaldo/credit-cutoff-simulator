"""Impressão digital do código, usada para invalidar caches quando o modelo muda."""

from __future__ import annotations

import hashlib
from pathlib import Path


def source_fingerprint(folder: str | Path | None = None) -> str:
    """Hash dos arquivos ``.py`` de ``folder`` (padrão: o próprio pacote ``cutoff``).

    O ``st.cache_data`` só invalida quando muda o código da função cacheada, não o
    das funções que ela chama. Passar este hash como argumento faz qualquer mudança
    em ``src/cutoff/`` gerar uma chave nova e recalcular.
    """
    folder = Path(__file__).parent if folder is None else Path(folder)
    digest = hashlib.sha256()
    for path in sorted(folder.glob("*.py")):
        digest.update(path.name.encode())  # arquivo novo, mesmo vazio, muda o hash
        digest.update(path.read_bytes())
    return digest.hexdigest()
