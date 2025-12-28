# Use a Windows base image that matches your Windows version
FROM mcr.microsoft.com/windows/servercore:1809

# Install Python
RUN powershell -Command Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.11.3/python-3.11.3-amd64.exe" -OutFile "python.exe" ; \
    Start-Process -FilePath "python.exe" -ArgumentList "/quiet InstallAllUsers=1 PrependPath=1" -Wait ; \
    Remove-Item -Path "python.exe"

# Set the working directory
WORKDIR /app

# Copy the requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Install the TA-Lib wheel file
RUN pip install ta_lib-0.6.0-cp311-cp311-win_arm64.whl

# Command to run your application
CMD ["python", "app.py"]