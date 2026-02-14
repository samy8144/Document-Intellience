Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")

' Get the directory where this script is located
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)

' Change to the script directory
WshShell.CurrentDirectory = scriptDir

' Start Streamlit in a hidden window
WshShell.Run "cmd /c venv\Scripts\python.exe -m streamlit run app.py --server.port 8501", 0, False

' Wait a moment for the server to start
WScript.Sleep 3000

' Open the browser
WshShell.Run "http://localhost:8501"

' Show success message
MsgBox "Document Intelligence Chatbot is starting!" & vbCrLf & vbCrLf & _
       "The app will open in your browser at:" & vbCrLf & _
       "http://localhost:8501" & vbCrLf & vbCrLf & _
       "To stop the server, use Task Manager to end the python.exe process.", _
       vbInformation, "Chatbot Started"
