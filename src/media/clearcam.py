"""Read an MP4 export from a separate ClearCam server on this computer."""

from contextlib import closing
from datetime import date
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from shutil import copyfileobj, disk_usage
from urllib.parse import urlencode


def download_recording(camera: str, day: date, destination: Path, port: int) -> None:
    # ClearCam unquotes the query before parsing it and uses both arguments in
    # filesystem paths. Accept camera names, never paths or URL characters.
    if camera in {"", ".", ".."} or not all(c.isalnum() or c in " -_." for c in camera):
        raise ValueError("Use the camera name as shown in ClearCam, without path or URL characters.")
    query = urlencode({"cam": camera, "date": day.isoformat()})
    try:
        with closing(HTTPConnection("127.0.0.1", port, timeout=120)) as client:
            client.request("GET", f"/export?{query}", headers={"Connection": "close"})
            with client.getresponse() as response:
                if response.status != 200 or response.headers.get_content_type() != "video/mp4":
                    raise RuntimeError("ClearCam did not return an MP4. Check the camera name and recording date.")
                size = response.length
                if not size:
                    raise RuntimeError("ClearCam returned an empty or incomplete export.")
                if size > disk_usage(destination.parent).free:
                    raise RuntimeError("There is not enough disk space for this recording.")
                with destination.open("xb") as output:
                    copyfileobj(response, output, length=1 << 20)
                    if output.tell() != size:
                        raise RuntimeError("The ClearCam export ended early. Try the import again.")
    except (OSError, HTTPException) as exc:
        raise RuntimeError(
            "Could not copy the recording. Check that ClearCam is running locally and the recording can be exported."
        ) from exc
