; Custom install step for Aristo.
;
; Model weights are NOT embedded inside Aristo-Setup-<ver>.exe (GitHub Releases
; enforces a 2 GB per-file limit). Instead, model assets can sit next to the
; installer ($EXEDIR) in either format:
;   1. Flat GitHub Release halbana files:
;        <model>__<batch>__<filename>
;      e.g. qwen4__batch_01__tiles-v1-lite-20g.q4w.part00
;      Moved automatically into $INSTDIR\resources\models\<model>\<batch>\<filename>
;      by the bundled restore-halbana.ps1 (instant on same NTFS volume).
;   2. Legacy split model zip:
;        Aristo-Windows-models.zip.part00, .part01, ...
;      Reassembled and extracted into $INSTDIR\resources\models via tar.exe.
;
; If no model files are present next to the installer, installation completes
; cleanly without a blocking dialog; users can place model files (nested or
; flat prefixed) in $INSTDIR\resources\models afterwards.

!macro customInstall
  CreateDirectory "$INSTDIR\resources\models"

  ; 1. Restore any flat GitHub Release halbana files sitting next to the installer
  IfFileExists "$INSTDIR\resources\restore-halbana.ps1" 0 checkLegacyZip
    DetailPrint "Checking $EXEDIR for Aristo model files..."
    nsExec::ExecToLog '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "$INSTDIR\resources\restore-halbana.ps1" -SourceDir "$EXEDIR" -DestDir "$INSTDIR\resources\models" -Quiet'
    Pop $0
    StrCmp $0 "0" checkLegacyZip
      DetailPrint "Aristo: restore-halbana.ps1 exited with code $0 (you can re-run resources\restore-halbana.bat later)."

  checkLegacyZip:
  ; 2. Legacy Aristo-Windows-models.zip.partNN support (if present next to installer)
  IfFileExists "$EXEDIR\Aristo-Windows-models.zip.part00" 0 done
    DetailPrint "Assembling Aristo model from legacy split zip parts..."
    nsExec::ExecToLog 'cmd /c copy /b "$EXEDIR\Aristo-Windows-models.zip.part*" "$PLUGINSDIR\models.zip"'
    Pop $0
    IfFileExists "$PLUGINSDIR\models.zip" 0 mergeFailed
    IfFileExists "$SYSDIR\tar.exe" 0 noTar
      DetailPrint "Extracting model into $INSTDIR\resources\models (this can take a few minutes)..."
      nsExec::ExecToLog '"$SYSDIR\tar.exe" -xf "$PLUGINSDIR\models.zip" -C "$INSTDIR\resources\models"'
      Pop $0
      Delete "$PLUGINSDIR\models.zip"
      IfFileExists "$INSTDIR\resources\models\*.gguf" done extractFailed
    extractFailed:
      DetailPrint "Aristo: legacy model extraction failed."
      Goto done
    noTar:
      DetailPrint "Aristo: Windows tar.exe was not found; skipping legacy zip extraction."
      Goto done
    mergeFailed:
      DetailPrint "Aristo: could not assemble legacy model zip parts."
      Goto done

  done:
!macroend
