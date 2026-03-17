import asyncio
import os
from telegram import Update
from telegram.request import HTTPXRequest
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

# Import the video processing function from your other file
from video_processor import process_video_for_bot

# --- PASTE YOUR BOT TOKEN HERE ---
TELEGRAM_BOT_TOKEN = "8470201913:AAHpT_CEmyGJ77-yjieg4nKMo1lCOZynLrE" 
# -----------------------------------

# This function runs when a user sends /start
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text('Hello! Send me a video of a bus, and I will check for footboard violators.')

# This function runs when a user sends a video
async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    video_file = await update.message.video.get_file()
    input_video_path = "test_bus1.mp4"
    await video_file.download_to_drive(input_video_path)
    
    await update.message.reply_text('Video received. Processing has started, please wait... ⏳')

    output_video_path = "output_video.mp4"
    
    # Run your video processing function
    violation_frames = process_video_for_bot(input_video_path, output_video_path)

    # Check if violations were found
    if violation_frames > 0:
        alert_message = f"🚨 ALERT! 🚨\nViolation detected in {violation_frames} frames."
        await update.message.reply_text(alert_message)
    else:
        await update.message.reply_text("✅ No violations were detected in the video.")

    # Send the processed video back
    await update.message.reply_video(video=open(output_video_path, 'rb'), caption='Here is the processed video.')

    # Clean up the files
    os.remove(input_video_path)
    os.remove(output_video_path)

def main() -> None:
    """Start the bot."""
    print("Starting bot...")
    request = HTTPXRequest(read_timeout=120, connect_timeout=120)
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).request(request).build()
    request = HTTPXRequest(
    read_timeout=120, 
    connect_timeout=120, 
    write_timeout=120  # Add this line for uploads
)

    # Register handlers
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.VIDEO, handle_video))

    # Run the bot
    application.run_polling()

if __name__ == '__main__':
    main()