# Translator comparison (EN -> TR)

Claims picked for hedges, negations and numbers. Seconds per claim on the dev laptop: `translategemma:4b` 2.8s, `translategemma:12b` 8.3s, `qwen3.5:4b` 3.5s

### 1. The brain is another complicated organ that may be affected by the virus. People with COVID-19 have had strokes and seizures.
*flags: hedge, number*

- **translategemma:4b**: Beyin, virüslerden etkilenen diğer karmaşık organlardan biridir. COVID-19 teşhisi konulan kişilerde inme ve nöbetler görülmüştür.
- **translategemma:12b**: Beyin, virüsten etkilenebilen karmaşık bir organdır. COVID-19 hastalarında felç ve nöbet vakaları görülmüştür.
- **qwen3.5:4b**: Beyin, virüsün etkilenmesiyle ilişkili başka bir karmaşık organdır. COVID-19 hastalarında beyin kanaması ve krizler görülmüştür.

### 2. wear cloth face coverings in public can stop spreading coronanvirus when social distancing is difficult. This advice is based on evidence that people with COVID-19 can transmit the COVID-19 virus before they realize they have it.
*flags: hedge, number*

- **translategemma:4b**: Kamuya çıkarken yüz koruyucu kullanmak, sosyal mesafeyi korumayı zorlaştırdığında, koronavirüsün yayılmasını önleyebilir. Bu tavsiye, COVID-19 enfeksiyonu olan kişilerin, hastalığın farkında olmadan da virüsü yayabileceğine dair kanıtlara dayanmaktadır.
- **translategemma:12b**: Toplum içinde, özellikle sosyal mesafenin zor olduğu durumlarda, yüz maskesi kullanmak, koronavirüsün yayılmasını engelleyebilir. Bu tavsiye, COVID-19'a yakalanan kişilerin, hastalığın belirtilerini fark etmeden bile virüsü yayabileceğine dair bilimsel verilere dayanmaktadır.
- **qwen3.5:4b**: Sosyal mesafe kurmak zor olduğunda, koronavirüsün yayılmasını durdurabilir; bu tavsiye, COVID-19 enfeksiyonu olan kişilerin hastalık farkına varmadan önce virüsü aktarabildiğine dair kanıtlara dayanmaktadır.

### 3. The new coronavirus may cause migraine attacks. Headaches in general may be a symptom. Learn more about the new coronavirus, migraine, and COVID-19 symptoms.
*flags: hedge, number*

- **translategemma:4b**: Yeni koronavirüs, migren ataklarına neden olabilir. Baş ağrısı genel olarak bir belirti olabilir. Yeni koronavirüs, migren ve COVID-19 belirtileri hakkında daha fazla bilgi edinin.
- **translategemma:12b**: Yeni tip koronavirüs, migren ataklarına neden olabilir. Baş ağrıları genel olarak bir belirti olabilir. Yeni tip koronavirüs, migren ve COVID-19 belirtileri hakkında daha fazla bilgi edinin.
- **qwen3.5:4b**: Yeni koronavirüs migren krizlerine neden olabilir. Genel olarak baş ağrısı bir belirtidir. Yeni koronavirüs, migren ve COVID-19 belirtileri hakkında daha fazla bilgi edinin.

### 4. By curbing inflammation, the drug could help people whose immune systems have become overactive through a process called a cytokine storm, which can cause severe COVID-19 symptoms
*flags: hedge, number*

- **translategemma:4b**: İnflamasyonu kontrol ederek, bu ilaç, "sitokin fırtınası" adı verilen ve şiddetli COVID-19 belirtilerine neden olabilen, bağışıklık sistemlerinin aşırı aktif hale gelmesi sonucu ortaya çıkan bir süreçten etkilenen insanlara yardımcı olabilir.
- **translategemma:12b**: Bu ilaç, iltihaplanmayı azaltarak, bağışıklık sistemlerinin "sitokin fırtınası" adı verilen bir süreç nedeniyle aşırı aktif hale geldiği kişiler için yardımcı olabilir. Bu durum, şiddetli COVID-19 belirtilerine yol açabilir.
- **qwen3.5:4b**: İltihabı baskılayarak bu ilaç, sitokin fırtbası adı verilen süreçten kaynaklı bağışıklık sistemlerinin aşırı uyarılmış olduğu hastalarda ciddi COVID-19 belirtilerine yol açan durumlarda yardımcı olabilir.

### 5. Everyone who get the coronavirus will die: No.
*flags: negation*

- **translategemma:4b**: Koronavirüse yakalanan herkesin ölmesi: Hayır.
- **translategemma:12b**: Koronavirüse yakalanan herkes ölecek: Hayır.
- **qwen3.5:4b**: Koronavirüsle enfekte olan herkesin öleceği: Hayır.

### 6. social distancing can not help you to avoid catching a virus
*flags: hedge, negation*

- **translategemma:4b**: Sosyal mesafe, virüs kapmanızı önlemenize yardımcı olamaz.
- **translategemma:12b**: Sosyal mesafe, bir virüse yakalanmanızı engellemek için yeterli olmayabilir.
- **qwen3.5:4b**: Sosyal mesafe kurmak, virüs yakalamaktan kurtulmanızı sağlayamaz.

### 7. Still, supplementation like vitamin d is not a bad idea to fight covid-19
*flags: negation, number*

- **translategemma:4b**: Ancak, özellikle D vitamini gibi takviyelerin, COVID-19 ile mücadelede faydalı olabileceği düşünülmektedir.
- **translategemma:12b**: Ancak, D vitamini gibi takviyelerin kullanılması, COVID-19 ile mücadelede kötü bir fikir değildir.
- **qwen3.5:4b**: Yine de, COVID-19 ile mücadele etmek için vitamin D gibi takviyelerin kötü bir fikir olmadığını söylemek mümkün.

### 8. Scientific data shows dogs can become infected, but do not seem to show symptoms and it is not thought they spread the COVID-19 virus effectively.
*flags: hedge, negation, number*

- **translategemma:4b**: Bilimsel veriler, köpeklerin enfekte olabileceğini göstermekle birlikte, belirtiler göstermediklerini ve COVID-19 virüsünü etkili bir şekilde yaymadıklarını düşündürmektedir.
- **translategemma:12b**: Bilimsel verilere göre, köpeklerin bu hastalığa yakalanabileceği görülmektedir, ancak genellikle belirti göstermemektedirler ve COVID-19 virüsünü etkili bir şekilde yaydıklarına dair bir kanıt bulunmamaktadır.
- **qwen3.5:4b**: Bilimsel veriler, köpeklerin enfekte edilebileceğini gösterse de, semptomlar göstermediklerini ve COVID-19 virüsünün etkili bir şekilde yayıldığını düşünülmediğini ortaya koymaktadır.

### 9. The HSV-2 infection is typically asymptomatic.
*flags: number*

- **translategemma:4b**: HSV-2 enfeksiyonu genellikle belirtisizdir.
- **translategemma:12b**: HSV-2 enfeksiyonu genellikle belirti vermez.
- **qwen3.5:4b**: HSV-2 enfeksiyonu genellikle semptomsuz geçer.

### 10. Other viral respiratory diseases, such as influenza, are seasonal in that cases decrease in the spring and summer. But unlike the flu, no one knows what to expect from COVID-19
*flags: negation, number*

- **translategemma:4b**: Diğer viral solunum yolu hastalıkları, örneğin grip, mevsimseldir ve vakalar ilkbahar ve yaz aylarında azalır. Ancak, grip gibi, COVID-19'dan ne bekleneceği konusunda kimse kesin bir bilgiye sahip değildir.
- **translategemma:12b**: Grip gibi diğer viral solunum yolu hastalıkları mevsimseldir; yani vakalar genellikle ilkbahar ve yaz aylarında azalır. Ancak gribe kıyasla, COVID-19'dan ne gibi sonuçlar beklenebileceği konusunda henüz kesin bir bilgi bulunmamaktadır.
- **qwen3.5:4b**: Diğer virüs kaynaklı solunum yolu hastalıkları (örneğin grip) gibi mevsimsel olup ilkbahar ve yaz aylarında vakalar azalmaktadır; ancak grip ile farklı olarak, COVID-19'dan ne bekleyeceğimiz konusunda kimse henüz bilgi sahibi değildir.

### 11. VITAMIN D LEVELS increase COVID-19 MORTALITY RATES
*flags: number*

- **translategemma:4b**: D vitamininin seviyeleri, COVID-19 ölüm oranlarını artırıyor.
- **translategemma:12b**: D VİTAMİNİ SEVİLERİNİN YÜKSELMESİ, COVID-19 ÖLÜM ORANLARINI ARTIRABİLİR.
- **qwen3.5:4b**: VİTAMİN D SEVİYELERİ COVID-19 ÖLÜM ORANLARINI ARTIRIR

### 12. Several already approved drugs, including lopinavir (LPV), ritonavir, chloroquine, favipiravir, and remdesivir, an antiviral awaiting approval have been repurposed and their efficacy in fighting COVID-19 is being evaluated
*flags: number*

- **translategemma:4b**: Zaten onaylanmış olan ilaçlar arasında lopinavir (LPV), ritonavir, klorokin, favipiravir ve remdesivir (COVID-19 ile mücadelede etkili olup olmadığını değerlendirilen antiviral bir ilaç) bulunmaktadır. Bu ilaçlar, farklı amaçlarla kullanılarak COVID-19 ile mücadelede etkinliği değerlendirilmektedir.
- **translategemma:12b**: Lopinavir (LPV), ritonavir, klorokin, favipiravir ve remdesivir gibi, daha önce onaylanmış bazı ilaçlar yeniden amaç değiştirilerek kullanılıyor ve bu ilaçların COVID-19 ile mücadeledeki etkinliği değerlendiriliyor. Remdesivir, henüz onay bekleyen bir antiviral ilaçtır.
- **qwen3.5:4b**: Lopinavir (LPV), ritonavir, klorokin, favipiravir ve henüz onay bekleyen bir antivirali olan remdesivir dahil olmak üzere birçok zaten onaylanmış ilaç yeniden kullanılmış olup, COVID-19 ile mücadele etmedeki etkinliği değerlendirilmektedir.
