from pytube import YouTube

def download(url:str):
    yt = YouTube(url);
    yt.streams
    ... .filter(file_extension='mp4')
    ... .order_by('resolution')
    ... .desc()
    ... .first()
    ... .download()
    
download('https://youtube.com/watch?v=zQmgR22dyoQ')