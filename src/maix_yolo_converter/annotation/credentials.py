from __future__ import annotations


SERVICE_NAME = "MaixYoloConverter.VisionAPI"


class CredentialStore:
    def __init__(self, service_name: str = SERVICE_NAME) -> None:
        self.service_name = service_name

    @staticmethod
    def _keyring():
        try:
            import keyring
        except ImportError as exc:
            raise RuntimeError("缺少 keyring，无法安全保存 API 密钥") from exc
        return keyring

    def set_api_key(self, endpoint: str, api_key: str) -> None:
        if not api_key.strip():
            self.delete_api_key(endpoint)
            return
        self._keyring().set_password(self.service_name, endpoint, api_key.strip())

    def get_api_key(self, endpoint: str) -> str:
        return self._keyring().get_password(self.service_name, endpoint) or ""

    def delete_api_key(self, endpoint: str) -> None:
        keyring = self._keyring()
        try:
            keyring.delete_password(self.service_name, endpoint)
        except keyring.errors.PasswordDeleteError:
            pass

