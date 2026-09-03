import asyncio
import logging
import os
import signal

import discord
from discord.ext import commands

from typing import Optional

from src.app.context import attach_runtime_services, mark_startup_ready, get_runtime_services
from src.app.runtime import (
    handle_incoming_message,
    initialize_runtime_services,
    shutdown_runtime_services,
)
from src.config import (
    ADMIN_DISCORD_ID,
    LOG_DIR,
    STORAGE_DIR,
    RUNTIME_DIR,
    BOT_DISPLAY_NAME,
    ensure_storage_layout,
)

TOKEN = os.getenv("DISCORD_BOT_TOKEN")

def _setup_logging() -> None:
    os.makedirs(STORAGE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    log_file_path = os.path.join(LOG_DIR, f"{BOT_DISPLAY_NAME}.log")
    logging.basicConfig(
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        level=logging.WARNING,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file_path, encoding="utf-8"),
        ],
        force=True,
    )
    logging.getLogger("discord").setLevel(logging.WARNING)
    logging.getLogger("discord.gateway").setLevel(logging.WARNING)
    logging.getLogger("discord.client").setLevel(logging.ERROR)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


_setup_logging()
logger = logging.getLogger(__name__)


def _install_signal_cleanup():
    def _handle_stop(signum, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_stop)
        except Exception:
            pass


_install_signal_cleanup()


class Chappie(commands.Bot):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True
        proxy = os.getenv("DISCORD_PROXY") or os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY") or os.getenv("https_proxy") or os.getenv("http_proxy")
        super().__init__(command_prefix="!", intents=intents, proxy=proxy)

    async def setup_hook(self) -> None:
        print("[STARTUP] Initializing core services...")
        services = await asyncio.to_thread(initialize_runtime_services)
        attach_runtime_services(self, services)

        chat_handler = services.chat_handler
        print("[STARTUP] Services ready.")

        chat_handler.attach_bot(self)

        try:
            await asyncio.to_thread(chat_handler.refresh_runtime_capabilities)
        except Exception as e:
            print(f"[STARTUP] Service readiness failed: {e}")
            raise

        @self.tree.command(name="cancel", description="Membatalkan request yang sedang berjalan")
        async def cancel_command(interaction: discord.Interaction):
            await self._cancel_active_request(interaction)

        @self.tree.command(name="instruction", description="Memperbarui instruksi bot utama (system prompt)")
        @discord.app_commands.describe(text="Isi instruksi baru yang akan menimpa instruksi lama")
        async def instruction_command(interaction: discord.Interaction, text: str):
            await self._update_instruction(interaction, text)

        @self.tree.command(name="purge", description="Membersihkan total isi session, runtime cache, dan memori bot")
        async def purge_command(interaction: discord.Interaction):
            await self._confirm_purge(interaction)

        @self.tree.command(name="include_thoughts", description="Mengaktifkan atau menonaktifkan tampilan text proses berpikir di chat Discord")
        @discord.app_commands.describe(enabled="Set True untuk menampilkan text proses berpikir, False untuk menyembunyikannya")
        async def include_thoughts_command(interaction: discord.Interaction, enabled: bool):
            await self._update_include_thoughts_setting(interaction, enabled)

        @self.tree.command(name="model", description="Lihat atau ubah model AI yang aktif")
        @discord.app_commands.describe(
            action="Pilih 'info' untuk melihat model atau 'set' untuk mengubah",
            name="Nama model baru (jika action='set')",
        )
        @discord.app_commands.choices(action=[
            discord.app_commands.Choice(name="info", value="info"),
            discord.app_commands.Choice(name="set", value="set"),
        ])
        async def model_command(interaction: discord.Interaction, action: str, name: Optional[str] = None):
            await self._handle_model_command(interaction, action, name)

        @self.tree.command(name="memory", description="Lihat atau cari rekaman di database Long Term Memory (LTM)")
        @discord.app_commands.describe(
            action="Pilih 'list' untuk memori terbaru atau 'search' untuk pencarian semantik",
            query="Kata kunci pencarian (jika action='search')",
        )
        @discord.app_commands.choices(action=[
            discord.app_commands.Choice(name="list", value="list"),
            discord.app_commands.Choice(name="search", value="search"),
        ])
        async def memory_command(interaction: discord.Interaction, action: str, query: Optional[str] = None):
            await self._handle_memory_command(interaction, action, query)

        await self.tree.sync()

        mark_startup_ready(self, True)
        print(
            f"[STARTUP] Ready. Model: {chat_handler.chat_model_name}"
        )

    async def on_ready(self) -> None:
        if self.user:
            print(f"[STARTUP] Discord connected as {self.user} (ID: {self.user.id})")

    async def on_message(self, message: discord.Message) -> None:
        if self.user and message.author.id == self.user.id:
            return
        await handle_incoming_message(self, message)

    async def close(self) -> None:
        shutdown_runtime_services(self)
        logger.info("System shutdown.")
        await super().close()

    async def _update_instruction(self, interaction: discord.Interaction, text: str) -> None:
        admin_id = str(ADMIN_DISCORD_ID or "").strip()
        if admin_id and str(interaction.user.id) != admin_id:
            await interaction.response.send_message("Akses ditolak. Hanya owner yang dapat mengubah instruksi.", ephemeral=True)
            return

        try:
            services = get_runtime_services(self)
            bot_config = services.bot_config
            await asyncio.to_thread(bot_config.set_instruction, text)
            await interaction.response.send_message("Instruksi bot berhasil diperbarui dan disimpan!")
        except Exception as e:
            logger.error("Failed to update instruction: %s", e)
            await interaction.response.send_message(f"Gagal memperbarui instruksi: {e}", ephemeral=True)

    async def _update_include_thoughts_setting(self, interaction: discord.Interaction, enabled: bool) -> None:
        admin_id = str(ADMIN_DISCORD_ID or "").strip()
        if admin_id and str(interaction.user.id) != admin_id:
            await interaction.response.send_message("Akses ditolak. Hanya owner yang dapat mengubah pengaturan ini.", ephemeral=True)
            return

        try:
            services = get_runtime_services(self)
            bot_config = services.bot_config
            await asyncio.to_thread(bot_config.set_include_thoughts, enabled)
            status_str = "ditampilkan" if enabled else "disembunyikan"
            await interaction.response.send_message(f"Tampilan text proses berpikir model Gemini berhasil {status_str}!")
        except Exception as e:
            logger.error("Failed to update include thoughts setting: %s", e)
            await interaction.response.send_message(f"Gagal mengubah pengaturan tampilan proses berpikir: {e}", ephemeral=True)

    async def _handle_model_command(self, interaction: discord.Interaction, action: str, name: Optional[str] = None) -> None:
        admin_id = str(ADMIN_DISCORD_ID or "").strip()
        services = get_runtime_services(self)
        bot_config = services.bot_config
        chat_handler = services.chat_handler

        if action == "info" or not name:
            msg = f"**Model Aktif saat ini:**\n- Chat Model: `{chat_handler.chat_model_name}`\n- Background Model: `{chat_handler.background_model_name}`"
            await interaction.response.send_message(msg)
            return

        if admin_id and str(interaction.user.id) != admin_id:
            await interaction.response.send_message("Akses ditolak. Hanya owner yang dapat mengubah model.", ephemeral=True)
            return

        clean_name = str(name).strip()
        await asyncio.to_thread(bot_config.set_chat_model, clean_name)
        await asyncio.to_thread(chat_handler._refresh_llm_runtime_config)
        await interaction.response.send_message(f"Chat model berhasil diubah menjadi `{clean_name}`!")

    async def _handle_memory_command(self, interaction: discord.Interaction, action: str, query: Optional[str] = None) -> None:
        await interaction.response.defer(ephemeral=True)
        try:
            from src.services.database.memory import memory_db
            if action == "search":
                if not query or not query.strip():
                    await interaction.followup.send("Parameter query harus diisi untuk melakukan pencarian memori.", ephemeral=True)
                    return
                results = await asyncio.to_thread(memory_db.semantic_search, text=query.strip(), limit=5)
                if not results:
                    await interaction.followup.send(f"Tidak ada memori yang cocok dengan `{query}`.", ephemeral=True)
                    return
                lines = [f"**Hasil Pencarian Memori (`{query}`):**"]
                for r in results:
                    score = float(r.get("score") or 0.0)
                    txt = str(r.get("text") or r.get("path") or "").strip()
                    cat = r.get("category", "")
                    typ = r.get("type", "")
                    lines.append(f"- `[{typ}/{cat}]` ({score:.2f}): {txt[:120]}")
                await interaction.followup.send("\n".join(lines), ephemeral=True)
            else:
                memories = await asyncio.to_thread(memory_db.list_memories, limit=10)
                if not memories:
                    await interaction.followup.send("Database LTM masih kosong.", ephemeral=True)
                    return
                lines = ["**10 Rekaman Memori Terakhir:**"]
                for m in memories:
                    txt = str(m.get("text") or m.get("path") or "").strip()
                    cat = m.get("category", "")
                    typ = m.get("type", "")
                    mid = str(m.get("id", ""))[:8]
                    lines.append(f"- `{mid}` `[{typ}/{cat}]`: {txt[:100]}")
                await interaction.followup.send("\n".join(lines), ephemeral=True)
        except Exception as e:
            logger.error("Failed executing /memory command: %s", e)
            await interaction.followup.send(f"Gagal mengakses memori: {e}", ephemeral=True)

    async def _confirm_purge(self, interaction: discord.Interaction) -> None:
        admin_id = str(ADMIN_DISCORD_ID or "").strip()
        if admin_id and str(interaction.user.id) != admin_id:
            await interaction.response.send_message("Akses ditolak. Hanya owner yang dapat membersihkan data.", ephemeral=True)
            return

        view = discord.ui.View(timeout=30.0)

        async def do_purge(button_interaction: discord.Interaction):
            if admin_id and str(button_interaction.user.id) != admin_id:
                await button_interaction.response.send_message("Akses ditolak.", ephemeral=True)
                return
            await button_interaction.response.defer(ephemeral=True)
            view.stop()
            await self._purge_all_data(button_interaction)

        async def cancel_purge(button_interaction: discord.Interaction):
            await button_interaction.response.send_message("Pembersihan dibatalkan.", ephemeral=True)
            view.stop()

        confirm = discord.ui.Button(label="Ya, bersihkan semua", style=discord.ButtonStyle.danger)
        cancel = discord.ui.Button(label="Batal", style=discord.ButtonStyle.secondary)
        confirm.callback = do_purge
        cancel.callback = cancel_purge
        view.add_item(confirm)
        view.add_item(cancel)

        await interaction.response.send_message(
            "⚠️ Ini akan menghapus TOTAL: session percakapan, runtime cache, dan seluruh isi database memori (LTM).\nTindakan tidak dapat dibatalkan. Yakin?",
            view=view,
            ephemeral=True,
        )

    async def _purge_all_data(self, interaction: discord.Interaction) -> None:
        admin_id = str(ADMIN_DISCORD_ID or "").strip()
        if admin_id and str(interaction.user.id) != admin_id:
            await interaction.followup.send("Akses ditolak. Hanya owner yang dapat membersihkan data.", ephemeral=True)
            return

        try:
            services = get_runtime_services(self)
        except Exception:
            await interaction.followup.send("Layanan sistem belum siap.", ephemeral=True)
            return
        try:
            if services.chat_handler and services.chat_handler.session_manager:
                services.chat_handler.session_manager.clear_session()

            def clear_runtime_files():
                if os.path.exists(RUNTIME_DIR):
                    for root, dirs, files in os.walk(RUNTIME_DIR, topdown=False):
                        for name in files:
                            file_path = os.path.join(root, name)
                            try:
                                os.remove(file_path)
                            except Exception:
                                pass
                        for name in dirs:
                            dir_path = os.path.join(root, name)
                            try:
                                os.rmdir(dir_path)
                            except Exception:
                                pass
                ensure_storage_layout()

            await asyncio.to_thread(clear_runtime_files)

            from src.services.database.memory import memory_db
            await asyncio.to_thread(memory_db.clear)

            await interaction.followup.send(
                "Seluruh data dibersihkan total: session, runtime cache, dan database memori (LTM).",
                ephemeral=True,
            )
        except Exception as e:
            logger.error("Failed to purge data: %s", e)
            await interaction.followup.send(f"Gagal membersihkan data: {e}", ephemeral=True)



    async def _cancel_active_request(self, interaction: discord.Interaction) -> None:
        admin_id = str(ADMIN_DISCORD_ID or "").strip()
        if admin_id and str(interaction.user.id) != admin_id:
            await interaction.response.send_message("Akses ditolak. Hanya owner yang dapat membatalkan request.", ephemeral=True)
            return

        # Defer immediately so we never hit Discord's 3s interaction timeout,
        # then do the (potentially slow) cancel work in the background.
        await interaction.response.defer(ephemeral=True)
        try:
            services = get_runtime_services(self)
            chat_handler = services.chat_handler
            active_bridge = chat_handler.get_active_request_bridge()
            if active_bridge is not None:
                active_bridge.cancel()
                if getattr(active_bridge, "task", None):
                    active_bridge.task.cancel()
                await interaction.followup.send("Pembatalan diminta — request sedang dihentikan.")
            else:
                await interaction.followup.send("Tidak ada request yang sedang berjalan.", ephemeral=True)
        except Exception as e:
            logger.error("Failed to cancel active request: %s", e, exc_info=True)
            try:
                await interaction.followup.send("Gagal memproses pembatalan request.", ephemeral=True)
            except Exception:
                pass



def run() -> None:
    if not TOKEN:
        raise SystemExit("DISCORD_BOT_TOKEN missing — set it in your .env file or environment.")

    admin_id = str(ADMIN_DISCORD_ID or "").strip() or "(unset)"
    admin_mode = "open mode" if admin_id == "(unset)" else "owner-only mode"
    print(f"[STARTUP] Starting '{BOT_DISPLAY_NAME}' | {admin_mode} | storage='{STORAGE_DIR}'")

    import time
    while True:
        try:
            bot = Chappie()
            bot.run(TOKEN, log_handler=None)
            break
        except (KeyboardInterrupt, SystemExit):
            break
        except Exception as e:
            print(f"[ERROR] Connection failed: {e}")
            print("[INFO] Retrying in 10 seconds...")
            time.sleep(10)


if __name__ == "__main__":
    run()
