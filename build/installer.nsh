; Custom install step for Aristo.
;
; Model weights are NOT embedded inside Aristo-Setup-<ver>.exe (GitHub Releases
; enforces a 2 GB per-file limit). Instead, model assets can sit next to the
; installer ($EXEDIR) in any of these formats:
;   1. Flat GitHub Release files:  <model>__<batch>__<filename>
;      or package folders:         models\<model>\<batch>\<filename>
;      Placed in $INSTDIR\resources\models\<model>\<batch>\<filename> by the
;      bundled restore-halbana.ps1: hard-linked on the same NTFS volume, copied
;      from anywhere else (USB, network, read-only media). Sources are kept.
;   2. Legacy split model zip:
;        Aristo-Windows-models.zip.part00, .part01, ...
;      Reassembled and extracted into $INSTDIR\resources\models via tar.exe.
;
; If no model files are present next to the installer, installation completes
; cleanly without a blocking dialog; users can place model files (nested or
; flat prefixed) in $INSTDIR\resources\models afterwards.

!macro customInstall
  CreateDirectory "$INSTDIR\resources\models"

  ; 1. Place any model packages sitting next to the installer.
  ;    "$EXEDIR\." and not "$EXEDIR": when the installer sits in a drive root, $EXEDIR
  ;    can end in a backslash, which would escape the closing quote of the argument.
  IfFileExists "$INSTDIR\resources\restore-halbana.ps1" 0 checkLegacyZip
    DetailPrint "Checking $EXEDIR for Aristo model files..."
    nsExec::ExecToLog '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "$INSTDIR\resources\restore-halbana.ps1" -SourceDir "$EXEDIR\." -DestDir "$INSTDIR\resources\models" -Quiet'
    Pop $0
    StrCmp $0 "0" checkLegacyZip
      DetailPrint "Aristo: restore-halbana.ps1 exited with code $0 (you can re-run resources\restore-halbana.bat later)."
      StrCmp $0 "2" 0 +3
        MessageBox MB_OK|MB_ICONEXCLAMATION "Aristo was installed, but the model files were not copied: there is not enough free disk space.$\r$\n$\r$\nFree some space and run the installer again." /SD IDOK
        Goto checkLegacyZip
      MessageBox MB_OK|MB_ICONEXCLAMATION "Aristo was installed, but the model files next to the installer could not be copied.$\r$\n$\r$\nCopy the model folders by hand into:$\r$\n$INSTDIR\resources\models" /SD IDOK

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
